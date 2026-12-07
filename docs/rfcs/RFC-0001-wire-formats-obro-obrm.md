# RFC-0001: Binary Wire Formats for `OBRO` (`.obp`) and `OBRM` (`.obm`)

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-03
- Target milestone: v0.2

## Summary

This RFC specifies the canonical binary wire formats for Oboro proof artifacts (`.obp`, magic `"OBRO"`) and certified model manifests (`.obm`, magic `"OBRM"`). It locks the shared 16-byte fixed wire header (`ObroHeader` and `ObrmHeader`), the full Section `0..5` `.obp` payload layout and Section `0..2` `.obm` container layout, canonical `M31` (`< 2^31 - 1`) and extension-field little-endian serialization, fail-closed parsing with explicit untrusted allocation limits (`WireLimits`), and the migration path from the `v0.1.0` prototype payload in `oboro-verifier` to shared zero-dependency codecs split cleanly across `oboro-core::wire` and `oboro-pcs::wire`.

## Motivation

In `v0.1.0`, `crates/oboro-core/src/wire.rs` implements the 16-byte `ObroHeader` and `ObrmHeader` prefixes, while `crates/oboro-verifier/src/lib.rs` defines flat prototype `ObpProof` and `ObmCertificate` codecs that diverge from [SPEC.md](../../SPEC.md) §5.2–§5.3 in four ways:

1. **Missing canonical section framing**: `ObpProof` omits Section `0` public statement anchors (`session_id`, `trie_edge_id`, `e_epoch`, `B`, static/KV digests, MoE and IO sub-modes), Section `2` `Q49-1r` pre-committed `mu_stack` and pushforward roots, `BDT-GKR` / `NC-1342` transcripts, multi-level Circle-Ligerito fold roots, and Section `5` `Q44` deduplicated openings. `ObmCertificate` encodes a single toy matrix rather than the `ModelBlueprintDescriptor`, `SourceRootTable`, and prover-local `CodewordShardMap`.
2. **Inverted crate layering**: Because `ObpProof`, `ObmCertificate`, and `PublicStatement` live inside `oboro-verifier`, `oboro-prover` currently depends on `oboro-verifier`, violating clean prover/verifier separation (`RFC-0011`).
3. **Unbounded allocation hazard on untrusted inputs**: `Cursor::read_ext12_vec` and `Cursor::read_m31_vec` in `crates/oboro-verifier/src/lib.rs` cap `Vec::with_capacity` at `4096` but still loop `0..len` for any `u32` `len`, allowing crafted proofs with huge `len` headers to burn CPU before hitting EOF and lacking explicit per-section and total-artifact bounds.
4. **Unenforced profile and regime bindings**: `v0.1.0` deserializes `ArithmeticProfile` (`0x01..=0x05`) and `RegimeFlags` without enforcing profile-dependent extension element width (`48 B` `Ext12M31` vs `64 B` `Ext16M31`) or regime-dependent section invariants at the wire boundary.

Locking the canonical `PROTOCOL_VERSION_V1` wire framing in `v0.2` provides a single, self-delimited, fail-closed binary contract shared by `oboro-prover`, `oboro-verifier`, `oboro-cli`, and downstream auditors.

## Goals

1. Specify exact byte-for-byte framing for the 16-byte `OBRO`/`OBRM` headers, `.obp` Sections `0..5`, and `.obm` Sections `0..2`.
2. Guarantee deterministic canonical serialization: every valid semantic artifact maps to exactly one byte sequence, with little-endian integers and strict canonical `M31` (`0 <= v < 2^31 - 1`).
3. Enforce fail-closed decoding on untrusted buffers: reject non-zero `reserved` bytes, unknown `RegimeFlags` bits, missing `ZK_TV0` bit under ZK policy, payload length mismatches, trailing bytes, non-canonical field limbs, duplicate or out-of-order section tags, and lengths exceeding `WireLimits`.
4. Separate verifier-only `.obm` manifests (`< 256 KB` for Llama 3.1 8B; `< 512 KB` for Llama 4 Maverick `400.71B`) cleanly from prover-only host `CodewordShardMap` metadata (`Section 2`).
5. Partition canonical wire codecs cleanly across `oboro-core::wire` (16-byte `ObroHeader`/`ObrmHeader`, `ArithmeticProfile`, `RegimeFlags`, `PublicStatement`, `WireCursor`, `WireLimits`, `WireError`) and `oboro-pcs::wire` (PCS-dependent `ObmCertificate`, `ObpProof`, `Q44DeduplicatedProof`, `OpenedColumnPair`) so `oboro-prover` and `oboro-verifier` share zero-dependency `#![forbid(unsafe_code)]` parsers without circular or inverted crate dependencies.
6. Define strict wire versioning and forward/backward evolution rules that never silently relax soundness or zero-knowledge flags.

## Non-Goals

1. Defining human-readable JSON, CBOR, or Protobuf proof encodings (CLI `inspect` renders decoded structs for humans; wire artifacts are binary only).
2. Compressing `.obp` or `.obm` payloads with general-purpose codecs (zstd/gzip) inside `OBRO`/`OBRM` framing, since salted hashes and uniformly masked field elements are incompressible and decompression bombs widen the parser attack surface.
3. Specifying the internal algebraic verification rules for sumcheck, `BDT-GKR`, `Q44` Merkle paths, or `MaskLedger` (covered by [RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md), [RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md), [RFC-0004](./RFC-0004-mask-ledger-and-zero-materialization-zk.md), and [RFC-0008](./RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md)).
4. Specifying the binary layout of raw host L0 codeword shard files referenced by `.obm` Section `2` (covered by [RFC-0014](./RFC-0014-model-certification-and-serving-bridge.md)).

## Proposed Design

### 1. Primitive canonical encodings

All multi-byte integers are encoded in **little-endian** byte order with no alignment padding and no variable-length integer (varint/LEB128) encodings.

| Primitive | Wire width | Canonical validity rule | Rejection error |
| :--- | ---: | :--- | :--- |
| `u8`, `u16`, `u32`, `u64` | `1, 2, 4, 8 B` | Little-endian fixed width. | `WireError::UnexpectedEof` |
| `Digest512` (`[u8; 64]`) | `64 B` | Raw 512-bit `SHA-512` digest. | `WireError::UnexpectedEof` |
| `Salt512` (`[u8; 64]`) | `64 B` | Raw 512-bit CSPRNG Merkle leaf salt. | `WireError::UnexpectedEof` |
| `Id256` (`[u8; 32]`) | `32 B` | Raw 256-bit `session_id` or `trie_edge_id`. | `WireError::UnexpectedEof` |
| `M31` | `4 B` | `u32::from_le_bytes < 0x7FFF_FFFF` (`2^31 - 1`). Both `0x7FFF_FFFF` (`p`) and any value with bit 31 set (`>= 2^31`) MUST be rejected. | `WireError::NonCanonicalM31 { raw }` |
| `Ext12M31` | `48 B` | `12` contiguous canonical `M31` limbs in basis order `[a0..a11]` matching `Ext12M31::to_m31_limbs()`. | `WireError::NonCanonicalM31 { raw }` |
| `Ext16M31` | `64 B` | `16` contiguous canonical `M31` limbs in basis order `[a0..a15]` matching `Ext16M31::to_m31_limbs()` ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md)). | `WireError::NonCanonicalM31 { raw }` |
| `ExtScalar` | `48 B` or `64 B` | Width fixed solely by header byte `5` (`ArithmeticProfile::ExactCqis16M31Td` -> `64 B`; profiles `0x01, 0x03, 0x04, 0x05` -> `48 B`). | `WireError::ProfileScalarWidthMismatch` |
| `Vec<T>` | `4 B` + `len * size(T)` | `u32` element count checked against both the caller's explicit `max_len` cap AND remaining buffer bytes before any heap allocation. | `WireError::VectorLengthExceeded` / `WireError::UnexpectedEof` |
| `Utf8Str` (`.obm` Section `2` URI only) | `2 B` + `len` | `u16` byte length `<= 1024`, valid UTF-8, no NUL bytes, no `..` path traversal segments. | `WireError::InvalidUtf8OrUri` |

### 2. Fixed 16-byte wire header (`ObroHeader` / `ObrmHeader`)

Both `.obp` and `.obm` files begin with the exact 16-byte prefix defined in `crates/oboro-core/src/wire.rs` and [SPEC.md](../../SPEC.md) §5.1:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         Magic: "OBRO" (0x4F42524F) or "OBRM" (0x4F42524D)     |  bytes 0..4
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| Version (0x01)| ArithProfile  |  RegimeFlags  | Reserved(0x00)|  bytes 4..8
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                                                               |
+               Payload Byte Length (u64 little-endian)         +  bytes 8..16
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

Header fields have the following wire meanings. The compact proof transcript normalizes the transport length as specified under **Online transcript framing**.

| Offset | Field | Allowed values (`v1`) | Fail-closed rejection rule |
| :--- | :--- | :--- | :--- |
| `0..4` | `magic` | `[0x4F, 0x42, 0x52, 0x4F]` (`"OBRO"`) or `[0x4F, 0x42, 0x52, 0x4D]` (`"OBRM"`) | Any other 4-byte sequence -> `WireError::InvalidMagic`. |
| `4` | `version` | `0x01` (`PROTOCOL_VERSION_V1`) | Any other byte -> `WireError::UnsupportedVersion`. |
| `5` | `profile` | `0x01` `ExactCqis12M31WorldB`, `0x02` `ExactCqis16M31Td`, `0x03` `NativeFp8Ziv`, `0x04` `NativeBf16Ziv`, `0x05` `NativeMxfp4Ziv` | Any other byte -> `WireError::UnknownProfile`. |
| `6` | `flags` | Bit `0` (`0x01`): `M_CACHED` (`1` = `M-Cached`, `0` = `M-Stream`); Bit `1` (`0x02`): `B_SYNC` (`1` = `B-Sync`, `0` = single/`B-Async`); Bit `2` (`0x04`): `ACTIVE_MOE` (`1` = `(k,j)`-first `e`-last MoE); Bit `3` (`0x08`): `ZK_TV0` (`1` = `TV = 0` ZK). Bits `4..7` MUST be `0`. | `(flags & !0x0F) != 0` -> `WireError::InvalidRegimeFlags`. If `require_zk_tv0 == true` and `(flags & 0x08) == 0` -> `WireError::MissingMandatoryZkTv0Flag`. |
| `7` | `reserved` | `0x00` | Any non-zero value -> `WireError::NonZeroReservedByte`. |
| `8..16` | `payload_len` | Exact byte count of `buf[16..]` (`u64` LE), bounded by `WireLimits::max_payload_bytes`. | `payload_len > max_payload_bytes` -> `WireError::PayloadTooLarge`; `buf.len() - 16 != payload_len` -> `WireError::PayloadLengthMismatch`. |

### 3. Section envelope framing

To guarantee unambiguous structural boundaries, zero-skip auditing, and clean extension diagnostics without sacrificing canonical determinism, every payload inside `PROTOCOL_VERSION_V1` consists of a strictly ordered sequence of **length-prefixed sections**:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| SectionId (u8)| SecFlags (u8) |        Reserved (0x0000)      |  bytes 0..4
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                   SectionBodyLen (u32 LE)                     |  bytes 4..8
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                   SectionBody (SectionBodyLen bytes)          |  bytes 8..(8+len)
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

Normative section-envelope rules:

1. **Strict ordering and cardinality**: `.obp` payloads MUST contain exactly six sections in strict ascending order `SectionId = 0, 1, 2, 3, 4, 5` (no omissions, no duplicates, no reordering). `.obm` payloads MUST contain Sections `0` and `1` in ascending order, followed optionally by Section `2` (`CodewordShardMap`) when distributed to prover hosts; verifier-only `.obm` manifests omit Section `2`.
2. **Fail-closed envelope fields**: Only proof Section 0 admits flag `0x01` for the public single-matrix relation. Inference Section 0 and all other sections require `0x00`; `Reserved` (`bytes 2..4`) MUST be `[0x00, 0x00]`.
3. **Exact inner consumption**: Each section parser receives a sub-slice `&payload[pos..pos + section_body_len]` and MUST consume every byte of that sub-slice; leftover bytes inside any section return `WireError::TrailingSectionBytes { section_id, remaining }`.
4. **Exact outer consumption**: After the final section, the top-level cursor MUST be at `payload_len`; trailing bytes return `WireError::TrailingPayloadBytes { remaining }`.

### 4. `.obp` (`OBRO`) payload framing (Sections `0..5`)

#### Section `0` (`SectionId = 0x00`): Public Statement Anchor

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `session_id` | `Id256` (`32 B`) | Unique proving session identifier bound into `Transcript512` and per-opening masks. |
| `trie_edge_id` | `Id256` (`32 B`) | `DLSM-KV` prefix-trie causal edge identifier (`[0; 32]` on fresh prefill). |
| `e_epoch` | `u64` | Monotonic model epoch index (`e_epoch < E_life`, validated against `.obm` `epochs_p`). |
| `batch_size_b` | `u16` | Request count `B in 1..=64`. If `B > 1` and `B_SYNC == 0`, indicates `Regime B-Async`. If `B == 1` and `B_SYNC == 1`, rejected as `WireError::InvalidRegimeCombination`. |
| `t_new` | `u32` | Newly proved tokens per request (`1 <= t_new <= 1_048_576`). |
| `t_ctx` | `u32` | Prior KV-cache context length (`t_ctx <= 1_048_576`, `t_ctx % 1024 == 0` when `t_ctx > 0`, `NC-0124`). |
| `t_chk` | `u32` | Checked output positions (`1 <= t_chk <= t_new`). |
| `world_b_numerator` | `u64` | Declared exact `GR-4` World B algebraic numerator `N_tot` (re-derived and verified by verifier; rejected if `> 520_191` on `12-M31`). |
| `model_manifest_digest` | `Digest512` (`64 B`) | `SHA-512` over the verifier `.obm` bytes (header + Sections `0..1`). |
| `ir_static_digest` | `Digest512` (`64 B`) | Static IR graph, architecture tuple, and `iRoPE`/`NoPE` schedule digest. |
| `lut_digest` | `Digest512` (`64 B`) | Static lookup table root (`rsqrt_q`, `exp_q`, `silu_q`, `sig_q`, `range_*`). |
| `rope_2d_root` | `Digest512` (`64 B`) | Broadcast `(t, i)` `RoPE` commitment root. |
| `kv_sys_root` | `Digest512` (`64 B`) | System-prompt `DLSM-KV` prefix root (`[0; 64]` if unused). |
| `kv_prev_root` | `Digest512` (`64 B`) | Prior-turn `DLSM-KV` root (`[0; 64]` on turn 0). |
| `kv_next_root` | `Digest512` (`64 B`) | Resulting post-turn `DLSM-KV` root. |
| `moe_sub_mode` | `u8` | `0x00` = `DenseNone` (must have `ACTIVE_MOE == 0`), `0x01` = `MoePrivateZk` (requires `ACTIVE_MOE == 1 && ZK_TV0 == 1`), `0x02` = `MoeActiveTouch` (requires `ACTIVE_MOE == 1`; forbidden when verifier policy mandates `MoePrivateZk`). |
| `io_mode` | `u8` | `0x01` = `PPub` (public prompt/output tokens follow), `0x02` = `PZk` (`B` salted IO commitment roots follow; `0` plaintext token IDs). |
| `io_descriptors` | Tagged array (`B` entries) | For `PPub`: per request `b`, `Vec<u32>` prompt tokens (`<= MAX_TOKENS_PER_REQ`) + `Vec<(u32, u32)>` `(pos, tok_id)` checked claims (`len == t_chk`). For `PZk`: `B` entries of `(io_commitment: Digest512, padded_t_act: u32)`. |

#### Client-authenticated private IO in proof version 2

For confidential inference, proof version `0x02` extends the private descriptor. The V1 reader accepts exactly 68 bytes per request in this part of Section 0. A V1 escrow receipt establishes which flat token stream the escrow holder can open. It carries no authenticated inference token source. The V2 prefix reader matches the received Section 0 bytes to the canonical encoding of independently authorized inputs. It returns the transcript and a cursor at Section 1. Confidential inference still requires the private relation and authenticated openings.

For V2 private IO (`io_mode = 0x02`), Section 0 carries exactly `B` descriptors in request order. Each occupies 132 bytes.

| Byte range | Contents |
| --- | --- |
| 0–63 | Canonical V1 escrow digest for this session and request index |
| 64–67 | Public padded token capacity, unsigned little endian |
| 68–131 | `token_source_root`, the 64-byte hiding PCS commitment to the token source for this request |

The source is identified by its token-source role and its zero-based request index. The trusted static inference plan fixes its row layout, domain, and masking parameters. The verifier takes the opening root from this descriptor. Section 1 still commits to each full phase-1 witness. The proof must authenticate the token evaluations used by the inference relation against the dedicated source and reject absent, duplicate or wrong-source openings. See [RFC-0004 §6](./RFC-0004-mask-ledger-and-zero-materialization-zk.md#6-p-zk-io-shielding).

The application supplies the expected statement independently through a client-authenticated channel. The verifier compares the identity, regime, model/IR and KV context, epoch, session, ordered descriptors and public capacities against that input before proof replay. The statement also supplies exactly one output rule per request. In request order, encode greedy lowest-index as the single byte `0x01`. Encode canonical inverse CDF as `0x02 || seed[32] || top_p_q16:u16le || temperature_q16:u16le`. These rules are external public inputs. Their tags determine their lengths, and the bound request count determines the length of the list. The authorized root binds private prompt/completion roles and checked positions.

Initialize `Transcript512` with `OBRO-sectioned-proof-v2/normalized-length`. Apply these four events in order before the first squeeze. Labels and domains are their exact ASCII bytes.

1. `absorb_wire_header` with transmitted header bytes 0–7 followed by eight zeros.
2. `absorb_bytes` with label `relation` and value `OBRO-private-token-inference-v2`.
3. `absorb_bytes` with label `section-0` and the complete canonical Section 0 body.
4. `absorb_bytes` with label `output-rules` and the concatenated rules in request order.

The decoder checks the exact transport and section lengths, ZK flag and version. All other causal barriers still apply. The authenticated channel supplies the authority for the expected input. The public file can be distributed without client authentication credentials or the escrow preimage.

#### Section `1` (`SectionId = 0x01`): Phase-1 Salted Witness and Rolling Weight Roots

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `wit_roots` | `Vec<Digest512>` | Exactly `B` `SaltedMerkleTree512` witness roots `M_wit[0..B-1]`. |
| `kv_delta_roots` | `Vec<Digest512>` | `<= MAX_KV_DELTA_SEGMENTS` (`64`) salted `DLSM-KV` delta block roots. |
| `rolling_weight_roots` | `Vec<RollingRootBinding>` | `0` when `e_epoch < P`, or active `P = 64` rolling `M_0^{(k)}` commitment roots (`source_id: u32, root: Digest512`) plus cross-commitment binding scalar `w_bind` verification record ([RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md)). |

#### Section `2` (`SectionId = 0x02`): Phase-2 Pre-Challenge Lookup and Pushforward Roots (`Q49-1r`)

All digests in Section `2` MUST be absorbed into `Transcript512` strictly before squeezing `Q49-1r` shared `(\beta, \alpha, \gamma)` and `B-Sync` `(r_b, \beta)`:

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `mu_stack_roots` | `Vec<Digest512>` | `<= MAX_LOOKUP_INSTANCES` (`64`) salted Merkle roots for pre-committed `mu_stack` multiplicity tables. |
| `vocab_pushforward_roots` | `Vec<Digest512>` | `<= 8` `LogUp*` pushforward roots `M_mpush` (empty when `Shout` is active below vocab crossover). |
| `moe_pushforward_roots` | `Vec<Digest512>` | `0` (dense or `Shout` `T <= 69`) or `24` roots (`p_l[0..127]` per Maverick MoE layer at `T >= 70`). |

The V2 `begin_private_lookup_roots_v2` and `bind_private_lookup_roots_v2` helpers implement the unrotated, one-multiplicity-stack case with `B_SYNC` clear. They use the four Section 0 events above. The issuer and verifier construct `PrivateLookupPlanV2` from the exact verifier-only `.obm` artifact and an independently compiled schedule. The manifest supplies the arithmetic profile, regime flags, epoch window and IR digest. The compiled relation supplies its expected IR digest and exact KV, vocabulary and MoE root counts. Construction checks both IR digests. Each proof prelude checks the canonical manifest SHA-512, IR digest, profile and flags against the application’s authenticated V2 inputs. Registration proof verification remains the model loader’s responsibility. The typed section codec also enforces exactly `B` witness roots and the wire limits for each vector.

In request order, absorb every Section 1 witness root with `absorb_phase1_root(b"wit_root", root)`. Absorb KV delta roots in wire order with `absorb_phase1_root(b"kv_delta_root", root)`. Call `begin_lookup_phase` with the single `mu_stack` root and the total expected pushforward count. Absorb the complete vocabulary vector with `absorb_phase2_lookup_root(b"vocab_pushforward_root", root)`, followed by the complete MoE vector with label `moe_pushforward_root`. Each category uses wire order. The returned linear transcript and Section 3 cursor permit subsequent replay. The remaining relation must enforce each root’s semantics, any joint digit-claim ordering and the per-request challenge schedule. Synchronized batches require a coordinated virtual-claim barrier. Rotated bindings require their cross-commitment proof.

#### Section `3` (`SectionId = 0x03`): Blinded IOP, Virtual Claims, and `BDT-GKR` Transcripts

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `stele_u_commitments` | `Vec<Digest512>` | Commitments to `Stele-U(X)` univariate mask rows (`1 + sum(d_j - 1)` `ExtScalar`s per sumcheck). |
| `psc_commitments` | `Vec<Digest512>` | Commitments to `PSC(Y)` endpoint-blinding polynomials and `R_ood` rows. |
| `virtual_digit_claims` | `Vec<ExtScalar>` | Exact length `B * total_claim_slots` (all `y_{b,g}` absorbed prior to squeezing `(r_b, beta)`, enforcing `R2` and `MF-3`). |
| `sumcheck_blocks` | `Vec<SumcheckBlockWire>` | Ordered sequence of sumcheck blocks (`block_id: u32`, `degree: u8` in `1..=6`, `num_rounds: u8 <= 30`, flattened `num_rounds * (degree + 1)` `ExtScalar` evaluations at `0..=degree`, plus final `PSC(Y)` `at_zero` polynomial evaluations and `delta_ood: ExtScalar`). |
| `bdt_gkr_transcript` | `BdtGkrWire` | Stacked Virtual `BDT-GKR` (`k_skip = 3`) layer round polynomials, cut-layer deterministic `F13` `(instance_id: u32, weight_claim: ExtScalar)` table, and dual `(orig_point, fin_point)` `NC-1342` selector evaluation pairs. |

For the unrotated V2 layout that co-commits both mask families inside each request’s Phase 1 witness tree, `replay_private_witness_mask_prefix_v2` checks both counted root tables against the complete ordered witness-root vector. Each table contains exactly one root per request. Repeating the same tree root in the two different role tables is intentional in this layout. A distinct commitment scheme requires its own mapping from the authenticated compiled relation.

On the linear V2 transcript returned by the Section 2 root barrier, absorb each matched Stele-U root in request order using `absorb_digest(b"stele_u_witness_root", root)`. Then absorb each matched PSC root with `absorb_digest(b"psc_witness_root", root)`. Squeeze the three shared Q49 field challenges with `squeeze_lookup_challenge` using labels `v2/q49/beta`, `v2/q49/alpha` and `v2/q49/gamma` in that order. The original manifest fixes the field. The returned state exposes the three challenges and read-only transcript progress. The two tables commit the prover to a choice of witness trees. Authenticating the mask rows, enforcing their span and single use, checking the lookup relation and drawing private PCS coordinates require the remaining IOP. Bytes following both tables do not participate in this draw.

For a singleton full-bucket CQIS projection, `PrivateSingleDigitVerifierV2` consumes the Section 3 mask-root replay above. The verifier obtains the source ID, block ID, two or four digit groups, and logical input/output widths from its authenticated compiler. Registered rows cover the high output bits and message columns cover the low output bits followed by the input bits, with the input index varying fastest. The implementation checks the exact dyadic dimensions against the original OBRM. The authorized bucket supplies the time width.

Absorb the two little-endian `u32` IDs (source, block) followed by the four bytes `[groups, log_t, log_j, log_k]` under `v2/single-digit-geometry`. Draw the time coordinates then output coordinates with labels `[b'r', axis, bit]`, low bit first, using axes `t` and `j`. Arm one complete typed claim batch, absorb all masked claims in group order under `digit_claim:` plus a single ordinal byte, and draw `digit_rlc_beta`. The masked running claim is the Horner evaluation of this vector at beta, with group zero as constant. Require one compiled block, degree two and exactly `log_k` rounds. Each round checks `g(0)+g(1)` against the running claim, absorbs the ordered canonical samples under `sc_g0, sc_g1, sc_g2`, draws the next `[b'r', b'k', bit]` and updates the claim by quadratic interpolation. The three terminal PSC samples use `psc_y0, psc_y1, psc_y2` and the zero sample must agree with the final claim. Draw nonzero `psc_r_y`, absorb the canonical `delta_ood`, then draw nonzero `u_ood_gamma`. Both mask challenges use the Mask phase. This restricted block requires the empty BDT-GKR record.

The resulting state can check the field equation `g_Y(r_y) + gamma * delta_ood = (sum_g beta^g * d_masked[g]) * w_masked + u_ood_masked` for supplied masked endpoint evaluations. Provenance of those values requires authenticated coupled coefficient rows, their prescribed mask subspace and the original source openings. Connecting the output point and digit claims to downstream gates also requires the full inference relation. This reduction grants no PCS opening authorization or confidential inference verdict.

#### Section `4` (`SectionId = 0x04`): Circle-Ligerito Recursive Fold Commitments and Coupled `u_1` Rows

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `level_roots` | `Vec<PcsLevelRootWire>` | Ordered recursive Ligerito fold levels `level_idx: u8` (`0..=L_max <= 8`), `tree_depth: u8 <= 30`, `root: Digest512`. Each `level_idx` arms a single-use `Transcript512` `NC-0630` barrier ([RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md)). |
| `coupled_u1_rows` | `Vec<CoupledU1RowWire>` | `source_tag: u32`, `log_cols_c: u8 <= 22`, `row: Vec<ExtScalar>` (`len == 1 << log_cols_c`) carrying `PSC`-masked coupled `u_1` vectors (`MF-2`), including `u1_u = U_row + gamma * R_ood` and terminal recursive polynomial coefficients. |

A verifier-only auxiliary relation, `PrivateModelFoldVerifierV2`, checks the sampled model-side equality of one singleton digit projection. Its registered IR is `SHA512("OBRO-V2-SINGLE-DIGIT-MODEL-FOLD-MASK-PREFIX-IR-1" || compiled_base_ir)`. The independent compiled base IR fixes the gate assignment and physical mask-prefix layout below. This domain excludes message-first registration from this check. Section 4 contains exactly level zero and one coefficient row, tagged with the original registered model source ID. Its field width, power-of-two coefficient width and Circle depth come from the OBRM. Require all coefficients after the mask and message prefix to be zero. The level root is the SHA-512 digest of `"OBRO-V2-DIRECT-MODEL-FOLD-ROW-1" || source_id:u32le || log_cols:u8 || width:u32le || canonical_row_bytes`. Require the actual row to match this digest.

After singleton Section 3 replay, absorb `[registered_domain_depth, compiled_cap_depth]` under `v2/model-fold-plan`. Arm level zero with the checked row digest under `v2/model-fold-u1`, then squeeze the original OBRM's `q_open` raw indices with replacement under `v2/model-fold-columns`. Section 5 contains exactly one Q44 segment. Authenticate it at these indices against the selected original OBRM source root. The physical data rows carry the high bits of the output index. At every distinct sampled point `q`, require `CircleFFT(u1)[q] = sum_j eq(r_j_high,j)*column[j] + r_y * pack(column[epoch_mask_block])`. The online epoch `e` selects limb rows beginning at `rows_data + (e+1)*D` where `D` is the extension degree. Row block zero belongs to registration. This auxiliary record has no token, digit-witness or Stele-U openings. It returns counts of raw draws and authenticated distinct equalities. These checks do not imply whole-codeword equality, a proximity bound, confidentiality or inference acceptance. See the [joint opening assumptions](../spec/02-field-pcs-and-zk-core.md#one-supplied-model-fold-at-level-zero).

`PrivateWitnessFoldVerifierV2` checks the singleton terminal against **both original trees** in a second auxiliary layout. Its OBRM IR digest is `SHA512("OBRO-V2-SINGLE-DIGIT-ALL-ROWS-MASK-PREFIX-IR-1" || compiled_base_ir || witness_source_id:u32le)`. The witness ID must be outside the registered model source IDs. The compiled gate, authorized time bucket, arithmetic field and original model obtain their geometry as above. The packed Stele mask requires at least one ordinary input round and a Circle domain of at least 128 points. The Phase 1 witness root retained by the same replay is the sole witness trust anchor for Section 5.

Section 4 contains one level-zero root and exactly `G+2` equal-width mask-prefix coefficient rows. Tags `0..G-1` identify the masked digit folds, tag `G` the masked model fold, and tag `G+1` the coupled Stele/OOD row. Require this order, the registered width and canonical field words. The SHA-512 row root covers `"OBRO-V2-DIRECT-ALL-ROWS-FOLD-1"` followed by the canonical counted row table, including every tag, width and length. Each row skips exactly the registered odd mask prefix for logical evaluation and has zero padding beyond its own message. A digit message covers the input width. Model message columns cover the packed tuple `(j_low,k)`. The Stele/OOD message contains three monomial coefficients per input-bit round, two coefficients multiplying `Y,Y²`, and the `G` digit-claim mask coefficients.

Evaluate the masked digits at the verifier's input point. Evaluate the masked model row with input bits first (fastest varying), then the remaining low output bits. Check the homogeneous Stele constraints on the packed input-round coefficients. For `m = log_k`, write each triple as `w_l(X)`. Evaluate `Psi(U+gamma*R) = sum_l w_l(r_l) prod_{j>l}r_j + (sum_g beta^g mask_g) prod_j r_j + r_y (u_y1 + r_y u_y2)`. Check the OOD-corrected terminal equation above from these supplied rows before the first PCS draw. Absorb `[registered_domain_depth, compiled_cap_depth]` under `v2/all-rows-fold-plan`, arm level zero with the checked complete row hash under `v2/all-rows-fold-u1`, then squeeze the registered raw query count under `v2/all-rows-fold-columns`.

Section 5 contains the original registered model segment followed by the original Phase 1 witness segment on the same domain and coordinates. Authenticate the full all-rows leaf at each distinct coordinate. Witness rows have the following fixed order.

| Witness rows | Count | Checked sampled contribution |
| --- | ---: | --- |
| Digit data in group-major, public time-slot order | `G*T` | `sum_t eq(r_t,t) data[g,t,q]` |
| One PSC mask per digit, in canonical extension limb order | `G*D` | Add `r_y * C_g[q]` to the corresponding digit fold |
| Stele/claim/PSC mask polynomial | `D` | `U[q]` |
| OOD mask polynomial | `D` | Add `gamma * R[q]` to the Stele row |

For each group, compare its sampled sum to Circle evaluation of the corresponding supplied digit row. Compare `U[q] + gamma*R[q]` to the last row, and check the original model fold from its epoch block as above. This establishes the checked terminal field equation and its sampled links to the two original roots. Token input/output, downstream claim provenance, digit ranges, lookup semantics, registration proximity, the multi-session ledger and whole-transcript privacy still require separate verification.

#### Singleton with detached token PSC blocks (auxiliary layout 1)

`PrivateTokenFoldVerifierV2` extends the preceding singleton check with four ordered client rows. Its registered IR is SHA-512 of the concatenation of `OBRO-V2-SINGLE-DIGIT-DETACHED-TOKEN-PSC-IR-1`, the 64-byte compiled base IR, witness and token source IDs (`u32le` each), token physical width, message length, odd mask length, lifetime raw capacity and within-proof raw draw count (`u64le` each), token Circle depth (`u32le`) and subtree cap (`u8`). The token ID, witness ID and all registered model IDs are distinct. All three original roots are distinct. The singleton client bucket fixes the token message length. The token source and model use the same odd coset, domain depth, cap and raw draw count. Their physical coefficient widths and prefix lengths may differ.

Section 4 keeps the original digit/model/Stele order and adds four rows in the client’s source order, `active`, `completion`, `checked`, `token_id`. Tags run from `0` to `G+5`. Each new row has its registered token width and zero padding after its prefix and message. Hash the entire counted table under `OBRO-V2-DIRECT-TOKEN-PSC-FOLD-1`. Check the original singleton terminal, absorb `[depth,cap]` under `v2/token-psc-1/plan`, arm level zero with this hash under `v2/token-psc-1/u1`, and draw `q_open` raw indices with replacement under `v2/token-psc-1/columns`.

The same parser accepts a local pre-opening frame containing precisely Sections 0 through 4 with its exact length. Because the transcript normalizes the header length, `prepare_draw` derives the same common raw query sequence for that frame as for the final artifact. It rejects a supplied Section 5 or any trailing data. Its one-use query token carries the original authenticated input, token assignment, witness root and checked coefficient barrier. `PrivateTokenDrawJournal::reserve_fold` checks the journal's immutable source ID, layout, request descriptor, root and raw count, then durably burns the attempt before returning public coordinates. Replaying a prefix costs another complete window. The receipt covers the original token source only. The lifetime of the detached witness masks is a separate constraint.

For a local custody preflight, `PrivateTokenPscGeneration::fresh` samples four dedicated extension rows, commits their physical limbs after the caller's original witness rows and returns the fresh salted Phase 1 root. It accepts a caller-selected bound on dense witness codeword cells. The owner has no mask, salt, opening or import accessor. Its consuming `burn` method reconstructs the original escrow rows locally, computes their four projections at the PSC coin of a fully replayed Sections 0–3 prefix, and consumes every mask slot in the ledger. The same linear transcript continues through the complete singleton coefficient barrier. The original source WAL charge must succeed before the caller can obtain a receipt with its public roots and raw coordinates. Aborting drops the four masks, including on an invalid prefix. Restarting creates fresh random masks and a new root. This preflight intentionally discards the original witness opening, so no complete proof can be served from it. Its scope covers these four additional blocks only. The caller still owns lifetime protection for the original digit/model/Stele blocks. Local WAL requires a trusted directory and healthy storage; an adversary restoring a VM snapshot can replay both the process's masks and the journal.

`PrivateTokenPscGeneration::fresh_retained` also retains the original Phase 1 codeword, salts and Merkle tree inside an opaque owner. The owner accepts the checked Sections 0–3 prefix exactly once. It uses the same four masks, row barrier and durable escrow charge as the preflight. It reconstructs the client's original tree from its escrow, salts and prefix, checks the root before charging the journal, and retains that exact tree in memory. Four contiguous token codeword rows suffice. After a successful charge it computes the exact three-segment byte budget, opens both original sources at the common raw indices, verifies the paths, and holds the canonical frame locally. It gathers token columns only for the distinct queried coordinates. A one-use continuation accepts the registered model segment of that precise length and invokes the full auxiliary wire verifier. Its output binds the exact artifact digest and four masked endpoints. The API exposes the public receipt, coordinates and sizes. It exports no coefficient rows, salts, source segments or complete proof bytes. A rejected model opening, size error after reservation or abandoned continuation spends the original draw window. A retry creates a new witness generation and burns a new window. This confined path leaves model-opening authorization, original input digit and Stele mask lifetimes, trusted rollback protection and full private inference admission open.

The same layout supports a local original-matrix owner. `PrivateSingletonModelRegistration::fresh` uses signed byte weights, independently samples each data row's hiding prefix and samples one extension PSC row per block. The physical block order is registration first, then online epochs in increasing order. Block zero stays reserved. Each codeword column includes every block and has its own 64-byte salt. The model owner first publishes this original root, then binds once to the complete authenticated verifier OBRM containing it. The model's existing lifetime budget covers certification and all online raw queries. This API produces only the online auxiliary relation.

`verify_with_registered_model` replays the original witness prefix, reserves the statement's exact next epoch in a WAL keyed to the original matrix root, then consumes the PSC ledger slot for physical block `e+1`. It combines the original model data rows at the transcript's high-output point with that PSC row at the original nonzero mask challenge. The token journal charges its own original source before any Q44 columns are selected. The issuer opens the original matrix, witness and client trees at the common raw indices and calls the existing auxiliary verifier. Before returning the masked endpoint it records the exact accepted artifact SHA-512 in the matrix WAL. A failed client charge still consumes the reserved matrix epoch. A later failure spends both reservations. The owner exposes no raw masked rows or proof frame. Local WAL durability covers process crashes on healthy storage. The registration secrets live in process memory, and restoring an old process or filesystem snapshot can defeat single use. Applications requiring rollback protection receive an error. Digit and Stele/OOD lifetime authority, proof of registration proximity and composition into confidential inference remain open.

The consuming local `PrivateSingletonModelGeneration::verify_signed_projection` operation also owns the original Phase 1 tape. Its caller supplies logical signed digits in `(g,t,k)` order and the independently committed Phase 2 roots. The issuer validates every digit in `[-256,255]`, the dyadic shape and the worst-case Boolean dot bound `K * 256 * 128 <= HALF_M31`. It samples fresh hiding prefixes on the original digit rows, an independent extension PSC per group, and independent packed Stele and OOD rows in the prescribed homogeneous subspace. Each packed row has independent non-homogeneous tail cells for its two terminal coefficients and group claim blinds. These blocks and all four token PSCs are committed in the original witness tree. The lookup prelude checks the supplied roots against the manifest schedule. This issuer supports zero KV-delta roots.

After the time and output challenges, the issuer reserves the exact original matrix epoch before using its PSC in any sumcheck or terminal message. It blinds all group dot claims before the RLC draw, computes every product round at 0, 1 and 2, then evaluates the terminal polynomial from the same checked-out witness and matrix masks. The OOD scalar precedes its mask combiner. One private operation constructs the coupled rows, burns the client draw window, verifies all three original sources, and commits the exact accepted artifact digest to the matrix journal. Only checked masked token endpoints and public metadata leave this operation. Its input digits come from the caller. Connecting them to authenticated inference activations and their signed decomposition, registration proximity, the independent Phase 2 relations and the downstream inference consumer remains necessary for confidential acceptance.

Section 5 contains exactly three Q44 segments at those coordinates. Their roots are the original OBRM matrix root, the original Phase 1 witness root and the authenticated Section 0 client root for request zero. The witness gains four contiguous, dedicated `D`-limb PSC blocks after its existing `G*T + (G+2)*D` rows. For each original client role `i` and distinct opening `q`, check `Eval(U_i,q) = client[q][i] + r_y * pack(witness[q][base+i*D .. base+(i+1)*D])`. Each `U_i` is a complete masked physical row. The original matrix, digit and Stele equations are retained.

The receiver evaluates the logical portion of each `U_i` at the original time challenge. Its single-use handoff compares all four masked MLEs, the time point and SHA-512 of the exact accepted auxiliary artifact against the next relation's claims. That relation must derive or bind its claims before its own challenges and prove the required inference constraints with the same mask semantics. The successor relation remains open. The local issuer above covers its registered singleton. Strict confidential verification retains `OBR-VRFY-013`. See the [fixed-coin privacy scope](../spec/02-field-pcs-and-zk-core.md#detached-client-token-rows).

#### Section `5` (`SectionId = 0x05`): `Q44` Deduplicated Salted Merkle Openings

Each opened tree segment (witness, `mu_stack`, model `JoinedTailPlan`, recursive levels) is encoded as a `Q44OpeningSegmentWire`:

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `source_id` | `u32` | Domain-separated VZP source ID bound into every leaf hash. |
| `active_rows` | `u32` | `R_act = R_data + R_mask` bound into the `+107 B` VZP leaf header (`1 <= active_rows <= MAX_ACTIVE_ROWS`). |
| `tree_depth` | `u8` | `d in 1..=30` (`N = 2^d`). |
| `cap_depth` | `u8` | `d_cap <= tree_depth` (`d_cap* = 11` for `d = 23`). |
| `frontier_bitmap` | `[u8; ceil(2^(d - d_cap) / 8)]` | Exactly `512 B` at `d = 23, d_cap* = 11` (`4,096` bits). Unused trailing bits if `d - d_cap < 3` MUST be `0`. |
| `frontier_root_count` | `u64` | Number of set bits in `frontier_bitmap` (cross-checked against popcount; together with `frontier_bitmap` forms the exact `520 B/seg` `Q44` header). `0 B` leaf indices are serialized on the wire; indices are re-squeezed deterministically from `Transcript512`. |
| `dedup_siblings` | `Vec<Digest512>` | Exact canonical bottom-up deduplicated `SHA-512` sibling hashes (`<= 18,476` at `d = 23, q_0 = 1,369`). Length MUST equal the exact count demanded by the deterministic `Q44` tree walk ([RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md)). |
| `leaf_salts` | `Vec<Salt512>` | Exactly `q_unique` (number of distinct sorted queried indices) `64 B` leaf salts in ascending queried-leaf order. |
| `opened_columns` | Flattened `M31` array | Exactly `q_unique * active_rows` canonical `M31` elements (`4 B` each, row-major per unique sorted leaf, no per-column `u32` length prefix). |

A Section 5 body starts with a `u32` segment count. Its segment records are contiguous. Standalone decoding checks the frontier bitmap, population, counts, canonical base-field limbs and section boundary. Verification additionally derives the queried indices from the transcript and authenticates each segment against its expected source, geometry and root.

#### Online transcript framing

Section 5 has a query-dependent length. For example, on an eight-leaf tree with cap depth two, one active row and two distinct draws, adjacent siblings need two authentication digests. Draws in opposite halves can need four. The segment changes from 291 to 419 bytes with the same public geometry and query count.

The compact proof transcript starts in domain `OBRO-sectioned-proof-v1/normalized-length`. It absorbs header bytes 0–7 followed by eight zero bytes, then the relation domain. The serialized header always carries the actual body length. Parsing checks exact outer length, every section length and complete consumption. The prover computes the transmitted length after drawing the queries and emits each selected leaf once. It never searches for a header length, retries a challenge or pads the proof. Security accounting still uses the original number of draws, including repeats.

The running public matrix fixture uses relation domain `public-single-matrix-v1` and Section 0 flag `0x01`. Its 144-byte body is the verifier manifest digest (64 bytes), epoch (u64), declared numerator (u64) and opaque public application digest (64 bytes). The prover and verifier bind that entire body before absorbing the salted witness root. The verifier derives the expected anchor from the externally supplied statement and the single-source custom manifest. The ordinary inference anchor keeps flag zero and retains its token and session requirements. The confidential API rejects the public fixture.

For this fixture the mask and PSC commitment tables each contain the witness root, which binds both masks in its physical rows. The single quadratic sumcheck block has ID zero. The Level 0 barrier hashes the four coupled rows in role order (digit 0, digit 1, model and packed mask), tagged 0 through 3. Section 5 contains the model and witness openings in that order. Their source IDs, row counts, roots and the subtrees at cap depth `min(tree_depth, 11)` must agree with the verifier’s expected geometry and draws.

### 5. `.obm` (`OBRM`) certified model container framing (Sections `0..2`)

An `.obm` container begins with `ObrmHeader` (`magic = "OBRM"`, `16 B`) followed by Sections `0` and `1` (mandatory for all verifiers and provers) and optional Section `2` (prover host only):

#### Section `0` (`SectionId = 0x00`): `ModelBlueprintDescriptor`

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `model_id` | `u32` | Canonical blueprint ID (`0x0001` = `Llama3_1_8B`, `0x0002` = `Llama4_Maverick_17B_128E`, `0xFFFF` = `CustomTestGeometry`). |
| `num_layers` | `u16` | `32` (8B) or `48` (Maverick). |
| `d_model` | `u32` | `4096` (8B) or `5120` (Maverick). |
| `d_ff_dense` | `u32` | `14336` or `16384`. |
| `d_ff_expert` | `u32` | `0` (dense) or `8192` (Maverick). |
| `num_routed_experts` | `u16` | `0` (dense) or `128` (Maverick). |
| `num_shared_experts` | `u16` | `0` (dense) or `1` (Maverick). |
| `num_q_heads` / `num_kv_heads` / `head_dim` | `u16` / `u16` / `u16` | `(32, 8, 128)` or `(40, 8, 128)`. |
| `vocab_size` / `vocab_padded` | `u32` / `u32` | `(128256, 131072)` or `(202048, 262144)`. |
| `irope_chunk_size` | `u32` | `0` (standard RoPE) or `8192` (Maverick). |
| `num_sources` | `u32` | `226` (8B) or up to `9,578` (Maverick dense + `24 * 128` expert-indexed `M_0^{reg}[l, e]` sources per [RFC-0005](./RFC-0005-single-pass-weights-and-batch-regimes.md)). |
| `uniform_log_cols_m0` | `u8` | `18` (`C_0 = 262,144`) in production `JoinedTailPlan` (`<= 22`). |
| `blowup_bits` | `u8` | `1` (Rate `1/2`, `q_open = 616`) or `2` (Rate `1/4`, `q_open = 360`). |
| `epochs_p` | `u32` | Certified working-epoch horizon `P` (`64` default rolling window). |
| `r_rand` | `u32` | Strictly odd Circle randomizer tail (`r_rand > 0 && (r_rand & 1) == 1`; even values rejected at parse time via `WireError::EvenCircleTail`). |
| `q_cert` / `q_open` | `u32` / `u32` | Unconditional `Policy 3 D/3` registration and opening query counts (`q_open > 0`, verified to achieve `eps_PCS <= 2^-360`). |
| `ir_static_digest` | `Digest512` | Binds the `.obm` blueprint to the exact compiled IR graph. |

#### Section `1` (`SectionId = 0x01`): `SourceRootTable` and Registration Certificate

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `sources` | `Vec<SourceDescriptorWire>` | Exact length `num_sources`. Each entry: `source_id: u32`, `layer_idx: u16`, `expert_idx: u16` (`0xFFFF` for non-routed), `rows_data: u32`, `rows_mask: u32` (`(1 + P) * D`), `cols_msg: u32`, `root: Digest512` (`84 B` per source including its root, or `18,984 B` for 226 entries before the count prefix). |
| `reg_proof_bytes` | `Vec<u8>` (`<= 2 MiB`) | One-shot offline ZK registration proof (`range_8` weight bound + `Policy 3 q_c` proximity certificate over `M_0^{reg}`). |

#### Detached approved-center equivalence for one original matrix

`PrivateMatrixCenterCheckV1` checks the **data rows** of the registered singleton source against a separately authenticated reference tree. The application must authenticate the reference's source ID, root, exact Circle encoding of its approved signed weights, independent hiding prefixes and salts, and exclusive custody for this one pairing. A root chosen by the prover supplies none of that provenance. Both trees use the same coefficient width, domain, signed matrix order and lifetime-sized mask prefix. The reference leaves contain only the data rows. The candidate leaves follow the original OBRM and include all registration and online PSC limbs.

The detached record starts with `OBEQ`, version byte 1 and three zero reserved bytes. The next `rows_data * r_rand` canonical little-endian M31 words are the candidate-minus-reference hiding-prefix coefficients in data-row order. All logical and padding differences are implicitly zero. Candidate and reference Q44 segments follow in that order. The record is external to the OBRM whose complete digest it binds.

A fresh linear transcript binds the normalized V2 header, complete OBRM SHA-512, registered IR, both source IDs, row counts, domain and cap depths, message and coefficient widths, mask length, certification raw draw count and the two original roots. A domain-separated SHA-512 over every difference coefficient forms the level-zero barrier. The verifier then samples exactly the registered `q_cert` common columns with replacement. It checks both original Q44 segments and, for every data row and sampled coordinate, requires the candidate symbol minus the approved symbol to equal the Circle evaluation of the submitted prefix difference.

For fixed trees and fixed differences before uniform interactive draws, the exact approved codeword plus those prefix polynomials is one codeword encoding the approved logical weights. If any data row differs at a column, that entire column is an error. When there are more than `e = floor((D-1)/3)` error columns, passing all checks has probability at most `((N-e-1)/N)^q_cert`. Within this radius the codeword is unique since `2e < D`. The receiver enforces the registered Policy 3 standalone far-word query count for a 360-bit sampling term and bounds its FFT work by an explicit data-row × domain-cell limit. This conditional interactive term does not account for Fiat–Shamir grinding, authentication failure, the provenance of the trusted center, signed range registration, proximity of the online PSC rows or full inference soundness.

Publishing all prefix differences couples disclosure lifetimes. To change the common logical signed weights in the fixed-coin algebraic experiment, solve for a prefix translation that fixes every sample in the union of both lifetimes. Apply the **same** translation to both prefixes. Every disclosed difference and every observed data symbol is preserved. The odd-prefix full-rank premise must hold for that union. If an independently reused reference supplies additional coordinates, its observations translate to candidate observations using the public differences and can determine a logical coefficient. The verifier reads supplied records. Its immutable off-line receipt can be combined with a checked signed projection only for the same normalized V2 header, statement, compiled gate, model source, complete manifest and approved center. The resulting handoff carries the actual registration digest and the original masked endpoint.

The optional local issuer constructs an exclusive data-only reference from signed checkpoint weights, independent prefix tapes and fresh leaf salts. The application authenticates its source ID and root separately. Certification consumes both the bound candidate model and this reference owner. It validates the independent pin, then reserves two domain-separated single-use WAL windows before computing prefix differences or opening either source. Both journals bind the exact checked certificate SHA-512 before a certified model handle is returned. A mismatched logical weight spends both windows. The reference leaves no reusable handle or additional opening. Online issuance continues with the candidate's existing model and client journals. Local WAL policy requires explicit permission for process-crash-only storage. VM and process snapshot rollback still require an external authority. Strict confidential verification retains `OBR-VRFY-013`.

#### Detached original matrix self-proximity

`OBSP/1` checks joint proximity of one original matrix's data, online PSCs and registration PSC in the occupied Circle coefficient subspace. The caller pins the original verifier OBRM and supplies an explicit source-cell work limit. A fresh registration transcript binds the normalized V2 header, complete OBRM digest, registered IR, source ID, row counts, cap and domain, coefficient geometry and certification window. It absorbs the original physical root before drawing a nonzero extension slope with fixed zero grinding.

The detached record begins with `OBSP`, version byte 1 and three zero reserved bytes. The next `r_rand + cols_msg` canonical little-endian extension elements are the occupied coefficients of one masked codeword. Padding is implicitly zero. The complete response coefficient digest precedes the common raw column draws. The remainder is the original source's Q44 segment. All data rows, the original online blocks in epoch order and the original registration block have consecutive powers of the same slope, with block zero last. Every opened limb and every response coefficient participates. The verifier derives row roles, field degree and all counts from authenticated geometry. It hashes the exact checked record into its receipt.

The standalone checker requires the sum of its interactive agreement and sampling terms to clear 360 bits. Its distance radius depends on the number of registered roles. Some geometries fail the algebraic floor regardless of query count. In the 4,096-column, width-2,048 fixture with one data row and one online epoch, the radius is 511. The first admissible certification counts are 1,871 for Ext12 and 1,869 for Ext16. The sealed issuer spends the original physical root's sole certification window and consumes its precommitted registration PSC through `MaskLedger` before producing the response. `OBSP/1` and `OBEQ/1` share this single-use authority. Their observations cannot be combined within that budget. Online issuance uses separate PSC slots and spends the original online window. Local WAL protection assumes a single authoritative store and excludes snapshot rollback.

A genuine codeword encoding 333 passes this detached proximity check. Establishing signed-byte range therefore needs an additional proof over the same original logical cells, with a jointly budgeted registration transcript and masks. External checkpoint identity, full Fiat–Shamir security and confidential inference admission remain separate obligations. [Agreement proof and fixed-coin masking scope](../../formal/original-matrix-self-proximity.md)

The 226-entry source table occupies 18,984 bytes before its count or registration proof. The proposed Maverick limit of 512 KiB is incompatible with a V1 table of 9,530 entries (800,520 bytes) or 9,578 entries (804,552 bytes). Even the 9,530 roots alone occupy 609,920 bytes. Detaching the registration proof leaves this lower bound unchanged. A reviewed source grouping or a versioned authenticated table is required. [Maverick layout](https://github.com/AbdelStark/oboro/issues/26) · [Registration](https://github.com/AbdelStark/oboro/issues/47)

#### Section `2` (`SectionId = 0x02`, optional, prover host only): `CodewordShardMap`

| Field | Type | Constraints / Semantics |
| :--- | :--- | :--- |
| `storage_regime` | `u8` | `0x01` = `Regime M-Cached` (`b = 1` or `b = 2` host codeword shards present), `0x00` = `Regime M-Stream` (`0` codeword shards; systematic weights only). |
| `shards` | `Vec<CodewordShardEntry>` | `<= 4096` entries; each has `shard_id: u32`, `source_id_start: u32`, `source_id_end: u32`, `byte_offset: u64`, `byte_len: u64`, `sha512_checksum: Digest512`, `uri: Utf8Str`. |
| `epoch_ledger_uri` | `Utf8Str` | Binding identifier for the monotonic saturating epoch store (`RFC-0012`). |

`oboro-verifier` MUST ignore or reject Section `2` via `ObmDecodeMode::VerifierOnly` (stripping or rejecting any `.obm` with Section `2` when configured for untrusted verifier isolation) and MUST compute `model_manifest_digest` strictly over `ObrmHeader(with payload_len = len(Sec0) + len(Sec1)) || Section 0 || Section 1` so verifier and prover agree on the exact same `model_manifest_digest` regardless of whether prover-local Section `2` is attached.

Shard source intervals include both endpoints. A single-source shard repeats the same source ID at each endpoint. Manifest decoding validates the descriptor and registration byte framing. The registration proof requires separate cryptographic verification. The public matrix fixture uses `CustomTestGeometry`, one source and an empty registration record.

The v0.2 Section 3 codec represents an empty BDT-GKR record with three zero `u32` counts for layer rounds, F13 claims and selector pairs. A nonempty record requires the BDT-GKR grammar and verifier. A sumcheck block stores its flattened round evaluations at the declared degree, then a counted terminal PSC polynomial and its OOD scalar.

### 6. Concrete Rust types and fail-closed parser API (`oboro-core::wire` and `oboro-pcs::wire`)

Module ownership is split strictly along the crate dependency DAG (`oboro-core` -> `oboro-pcs` -> `{oboro-prover, oboro-verifier}`):

- **`oboro-core::wire`**: 16-byte `ObroHeader`/`ObrmHeader`, `ArithmeticProfile`, `RegimeFlags`, `PublicStatement`, `MoeSubMode`, `IoBindingMode`, `WireCursor`, `WireLimits`, and `WireError`.
- **`oboro-pcs::wire`**: PCS-dependent container and proof codecs (`ObmCertificate`, `ObpProof`, `Q44DeduplicatedProof`, `OpenedColumnPair`) built on `oboro-core::wire::WireCursor`.

```rust
/// Explicit DoS and structural caps enforced before any heap allocation during wire parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireLimits {
    pub max_obp_bytes: usize,          // Default: 32 * 1024 * 1024 (32 MiB)
    pub max_obm_bytes: usize,          // Default: 2 * 1024 * 1024 (2 MiB)
    pub max_batch_size: u16,           // Default: 64
    pub max_sumcheck_rounds: u8,       // Default: 30 (MAX_VARS)
    pub max_sumcheck_blocks: usize,    // Default: 4_096
    pub max_q44_siblings: usize,       // Default: 32_768 per segment
    pub max_q44_unique_leaves: usize,  // Default: 4_096 per segment
    pub max_active_rows: u32,          // Default: 65_536 per segment
    pub max_sources: u32,              // Default: 16_384
}

impl Default for WireLimits {
    fn default() -> Self {
        Self {
            max_obp_bytes: 32 * 1024 * 1024,
            max_obm_bytes: 2 * 1024 * 1024,
            max_batch_size: 64,
            max_sumcheck_rounds: 30,
            max_sumcheck_blocks: 4_096,
            max_q44_siblings: 32_768,
            max_q44_unique_leaves: 4_096,
            max_active_rows: 65_536,
            max_sources: 16_384,
        }
    }
}

/// Fail-closed bounded wire reader; never panics, never allocates beyond remaining input or `max_len`.
pub struct WireCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireCursor<'a> {
    pub const fn new(buf: &'a [u8]) -> Self;
    pub const fn remaining(&self) -> usize;
    pub fn ensure_empty(&self, section_id: Option<u8>) -> Result<(), WireError>;
    pub fn read_exact(&mut self, n: usize) -> Result<&'a [u8], WireError>;
    pub fn read_u8(&mut self) -> Result<u8, WireError>;
    pub fn read_u16(&mut self) -> Result<u16, WireError>;
    pub fn read_u32(&mut self) -> Result<u32, WireError>;
    pub fn read_u64(&mut self) -> Result<u64, WireError>;
    pub fn read_digest512(&mut self) -> Result<[u8; 64], WireError>;
    pub fn read_m31(&mut self) -> Result<M31, WireError>;
    pub fn read_ext_scalar(&mut self, profile: ArithmeticProfile) -> Result<ExtScalar, WireError>;

    /// Reads a `u32`-prefixed vector, checking `len <= max_len` AND `len * elem_wire_bytes <= remaining()`
    /// strictly before `Vec::with_capacity(len)`.
    pub fn read_vec_bounded<T, F>(
        &mut self,
        max_len: usize,
        elem_wire_bytes: usize,
        decode_elem: F,
    ) -> Result<Vec<T>, WireError>
    where
        F: FnMut(&mut Self) -> Result<T, WireError>;

    /// Reads the 8-byte section header, verifies `id == expected_id`, `reserved == 0`,
    /// and returns a sub-cursor over the exact `section_body_len` slice.
    pub fn read_section(&mut self, expected_id: u8) -> Result<(u8, WireCursor<'a>), WireError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MoeSubMode {
    DenseNone = 0x00,
    MoePrivateZk = 0x01,
    MoeActiveTouch = 0x02,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum IoBindingMode {
    PPub = 0x01,
    PZk = 0x02,
}

#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    BufferTooShort { actual: usize },
    InvalidMagic { expected: [u8; 4], actual: [u8; 4] },
    UnsupportedVersion { version: u8 },
    UnknownProfile { profile: u8 },
    InvalidRegimeFlags { flags: u8 },
    InvalidRegimeCombination { reason: &'static str },
    MissingMandatoryZkTv0Flag,
    NonZeroReservedByte { byte: u8 },
    PayloadTooLarge { declared: u64, max_allowed: usize },
    PayloadLengthMismatch { declared: u64, actual: u64 },
    UnexpectedSectionId { expected: u8, actual: u8 },
    NonZeroSectionReserved { section_id: u8, bytes: [u8; 2] },
    UnexpectedSectionFlags { section_id: u8, flags: u8 },
    UnexpectedEof { needed: usize, remaining: usize },
    VectorLengthExceeded { declared: usize, max_allowed: usize },
    NonCanonicalM31 { raw: u32 },
    EvenCircleTail { r_rand: u32 },
    TrailingSectionBytes { section_id: u8, remaining: usize },
    TrailingPayloadBytes { remaining: usize },
    InvalidUtf8OrUri,
}
```

### 7. Wire schema evolution rules

1. **`PROTOCOL_VERSION_V1` (`0x01`) immutability**: Once `v0.2` tags `PROTOCOL_VERSION_V1` with the Section `0..5` / `0..2` layouts above, no existing byte offset, enum discriminant, or `RegimeFlags` bit may be redefined.
2. **Additive extensions**: New `ArithmeticProfile` values (`>= 0x06`, e.g., future `OPEN_ML_GATE` retrained profiles) or new `RegimeFlags` bits (`4..7`) require a new RFC; `v1` decoders MUST fail closed (`UnknownProfile` / `InvalidRegimeFlags`) when encountering them rather than ignoring unknown flags.
3. **Breaking layout changes**: Any change to the 16-byte header, section envelope, or existing section fields MUST increment `version` to `PROTOCOL_VERSION_V2` (`0x02`). Multi-version verifiers dispatch strictly on `buf[4]` and never silently coerce a `v2` proof through a `v1` parser.
4. The 132-byte private descriptor uses proof version 2. A V1 reader rejects that version, and a V2 private verifier rejects a V1 proof presented for that relation. A verifier never infers the version from the descriptor length.
5. **Header binding**. Each compact proof binds its header identity, relation and complete statement before the first challenge under the versioned domain above. A verifier rejects incorrect transmitted lengths and unknown versions, profiles and flags.

## Alternatives Considered

1. **Protobuf / FlatBuffers / CBOR with `serde` + `bincode`**:
   - *Rejected*: Violates `AGENTS.md §7` zero-external-dependency discipline, introduces non-canonical encodings (map key ordering, varint overlong forms, unknown field skipping that violates fail-closed auditing), and obscures exact byte-to-transcript bindings. A ~350-LOC hand-written `#![forbid(unsafe_code)]` `WireCursor` is easier to audit, fuzz, and formally verify.
2. **Variable-length integer (`LEB128` / `VLQ`) length prefixes**:
   - *Rejected*: Saves `< 0.01%` on multi-megabyte proofs while creating overlong-encoding malleability bugs and branch-heavy parsing. Fixed little-endian `u16`/`u32`/`u64` widths guarantee unique canonical representation.
3. **Keeping `v0.1.0` flat unsectioned `ObpProof` and adding optional fields via bitmasks**:
   - *Rejected*: Makes proof inspection (`oboro inspect`) impossible without running the full algebraic verifier, forces `oboro-prover` to keep depending on `oboro-verifier`, and tangles `Q49-1r` pre-challenge roots with post-challenge sumcheck rounds instead of making causal transcript phases visually and structurally explicit on the wire.
4. **Embedding host L0 codeword shards inside `.obm` files**:
   - *Rejected*: Llama 3.1 8B `b = 1` codewords are `70.87 GB` (`~3.21 TB` on Maverick), whereas stateless verifiers need only `< 256 KB` / `< 512 KB` of roots and metadata. Keeping Section `2` as an optional prover-only shard manifest preserves tiny verifier artifacts and single-digest binding.

## Drawbacks

1. **8 bytes of overhead per section envelope**: Adds `48 B` per `.obp` proof (6 sections) and `16..24 B` per `.obm` manifest — negligible against `4.0..12.0 MB` proofs.
2. **Breaking change from `v0.1.0` prototype `.obp`/`.obm` bytes**: Prototype `v0.1.0` artifacts emitted by `oboro demo` cannot be decoded by `v0.2` `PROTOCOL_VERSION_V1` parsers. This is acceptable because `v0.1.0` is a pre-release reference prototype with no external persisted proofs.
3. **Strict `WireLimits` defaults may require explicit override for exotic test geometries**: Verifiers targeting future contexts beyond `1M` tokens or `B > 64` must pass an explicit custom `WireLimits` struct rather than relying on `Default`.

## Migration / Rollout

1. **Step 1 (`v0.2`, `oboro-core::wire` & `oboro-pcs::wire`)**: Implement `WireCursor`, `WireLimits` (`32 MiB` `.obp` / `2 MiB` `.obm` defaults), `ExtScalar`, `PublicStatement`, `MoeSubMode`, `IoBindingMode`, and expanded `#[non_exhaustive] WireError` in `crates/oboro-core/src/wire.rs` (keeping `ObroHeader` and `ObrmHeader` API-compatible), and implement PCS-dependent `ObmCertificate`, `ObpProof`, `Q44DeduplicatedProof`, and `OpenedColumnPair` codecs in `crates/oboro-pcs/src/wire.rs`.
2. **Step 2 (`v0.2`, `oboro-verifier` & `oboro-prover`)**: Remove `ObpProof`, `ObmCertificate`, `OpenedColumnPair`, and `PublicStatement` definitions from `oboro-verifier`, switch both `oboro-prover` and `oboro-verifier` to import core wire primitives from `oboro-core::wire` and PCS artifact codecs from `oboro-pcs::wire`, and remove `oboro-verifier` from `oboro-prover/Cargo.toml` (coordinating with [RFC-0011](./RFC-0011-rust-public-api-and-error-taxonomy.md)).
3. **Step 3 (`v0.2`, `oboro-cli` & `oboro`)**: Add `oboro inspect <artifact.obp|artifact.obm>` dumping decoded header and section byte sizes without requiring weights, update `oboro demo` to emit full Section `0..5` `.obp` and Section `0..1` `.obm`, and update `nc9` in `crates/oboro/tests/negative_controls.rs`.
4. **Step 4 (`v0.3`–`v0.4`)**: Populate Section `2` (`mu_stack`, `LogUp*` pushforwards) and Section `3` (`BDT-GKR`, `NC-1342`) with live prover/verifier data as `RFC-0005`–`RFC-0009` land; Section `0..5` envelope layout stays frozen across `v0.2..v1.0`.

## Testing Strategy

1. **Canonical round-trip unit tests (`oboro-core::wire` & `oboro-pcs::wire`)**: Round-trip every `ArithmeticProfile` (`0x01..=0x05`), every legal `RegimeFlags` combination, `PPub` vs `PZk`, `DenseNone` vs `MoePrivateZk` vs `MoeActiveTouch`, and verifier-only vs prover-annotated `.obm`, verifying `model_manifest_digest` invariance when Section `2` is stripped.
2. **Fail-closed header and envelope negative controls (`nc9` expansion)**:
   - Mutate `magic`, `version != 0x01`, `profile = 0x00 / 0x06`, `flags` bits `4..7`, strip `ZK_TV0` with `require_zk_tv0 = true`, set `reserved = 0x01..0xFF`, mismatch `payload_len` by `+-1`.
   - Reorder sections (`0, 2, 1, ...`), duplicate a section, omit Section `5`, set non-zero section `reserved`, append `1` trailing byte inside Section `3`, append `1` trailing byte after Section `5`.
   - Inject `M31` value `0x7FFF_FFFF` (`p`) and `0x8000_0000` inside `Ext12M31`, `Ext16M31`, and Section `5` opened columns; assert `WireError::NonCanonicalM31`.
   - Inject incompatible combinations (`B = 1` with `B_SYNC = 1`, `MoePrivateZk` with `ACTIVE_MOE = 0` or `ZK_TV0 = 0`, `even r_rand` in `.obm` Section `0`).
3. **Untrusted-input DoS and fuzzing tests (`cargo-fuzz`, [RFC-0013](./RFC-0013-constructive-negative-control-harness.md))**:
   - Feed crafted inputs declaring `u32::MAX` vector lengths in `64 B` buffers; assert instant `Err(WireError::VectorLengthExceeded | UnexpectedEof)` with `0` large heap allocations.
   - Run differential fuzzing on `ObpProof::from_obp_bytes` and `ObmCertificate::from_obm_bytes` asserting zero panics, zero OOMs, and strict round-trip bijectivity (`decode(b) == Ok(x) => encode(x) == b`).

## Open Questions

- `OPEN QUESTION (Owner: @AbdelStark, Target: v0.4 / RFC-0014)`: Should `.obm` Section `1` embed the full `reg_proof_bytes` (`~50-150 KB` after `Q44` deduplication) inline in every verifier manifest, or support a detached `.obm.reg` proof file referenced by its `64 B` `SHA-512` digest so auditors can cache the registration proof separately? The source descriptors still occupy 18,984 bytes for 8B and at least 800,520 bytes for either proposed Maverick source count.
- `OPEN QUESTION (Owner: @AbdelStark, Target: v0.3 / RFC-0005)`: For `Regime B-Sync` batches (`B = 64`), should Section `0` `PPub` prompt token arrays support a shared-prefix deduplication header (common system prompt stored once + `B` suffixes), or keep flat per-request arrays for parser simplicity?

## References

- [SPEC.md](../../SPEC.md) §5 (`OBRO` `.obp` and `OBRM` `.obm` wire headers and section framing)
- [docs/spec/01-statement-and-threat-model.md](../spec/01-statement-and-threat-model.md) §1, §3, §4
- [docs/spec/10-data-model.md](../spec/10-data-model.md) (System data model and full byte schemas)
- [crates/oboro-core/src/wire.rs](../../crates/oboro-core/src/wire.rs) (`v0.1.0` header codec)
- [crates/oboro-verifier/src/lib.rs](../../crates/oboro-verifier/src/lib.rs) (`v0.1.0` prototype payload codec)
- [RFC-0002](./RFC-0002-field-tower-and-linear-transcript.md), [RFC-0003](./RFC-0003-circle-ligerito-policy3-pcs.md), [RFC-0011](./RFC-0011-rust-public-api-and-error-taxonomy.md), [RFC-0013](./RFC-0013-constructive-negative-control-harness.md)
