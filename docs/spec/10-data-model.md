# Data Model and Binary Wire Formats (`10-data-model.md`)

This document specifies Oboro's canonical primitive encodings, fixed 16-byte `OBRO`/`.obp` and `OBRM`/`.obm` headers, complete `v1.0` payload schemas (with explicit diff against the `v0.1.0` prototype layout in `crates/oboro-verifier/src/lib.rs`), `DLSM-KV` prefix-trie block descriptors, untrusted-input DoS bounds, and wire schema versioning policy.

---

## 1. Primitive Canonical Encodings

All multi-byte integers on the wire and inside `Transcript512` absorptions are **little-endian (LE)** unsigned integers unless explicitly noted (`SHA-512` internal padding follows FIPS 180-4 big-endian bit length).

| Primitive | Wire Size | Canonical Validity Rule | Non-Canonical Handling |
| :--- | :--- | :--- | :--- |
| `u8` / `u16` / `u32` / `u64` | `1 / 2 / 4 / 8 B` | Little-endian fixed width. | Truncation -> `WireError::UnexpectedEof` (`OBR-WIRE-009`). |
| `M31` | `4 B` | `raw_u32 < 2^31 - 1` (`0..=0x7FFF_FFFE`). `0x7FFF_FFFF` (`p`) and any value with `bit 31 == 1` are **forbidden**. | `M31::from_canonical_checked` returns `None` -> `OBR-WIRE-010`. |
| `CM31` | `8 B` | `[re: M31, im: M31]`, each canonical `< p`. | Rejected if either limb `>= p`. |
| `QM31` | `16 B` | `[c0.re, c0.im, c1.re, c1.im]`, each canonical `< p`. | Rejected if any limb `>= p`. |
| `Ext12M31` (`12-M31`) | `48 B` | 12 canonical `M31` limbs: `[c0.0..3, c1.0..3, c2.0..3]` in `QM31[w]/(w^3 - u)`. | `Ext12M31::from_le_bytes` rejects if any limb `>= p`. |
| `Ext16M31` (`16-M31`, `[v0.2]`) | `64 B` | 16 canonical `M31` limbs: `[c0..c3]` in `QM31[z]/(z^4 - u)`. | `Ext16M31::from_le_bytes` rejects if any limb `>= p`. |
| `Digest512` | `64 B` | Raw `SHA-512` output bytes. | Fixed `64 B`. |
| `LeafSalt` | `64 B` | Explicit CSPRNG salt (`LEAF_SALT_BYTES = 64`). | Fixed `64 B`; never omitted in `ZK_TV0` mode. |
| `VzpLeafPrefix` (`[v0.2]`) | `128 B` (`+107 B` over unsalted `21 B`) | Exact 1 FIPS 180-4 `SHA-512` block: `18 B` ASCII tag `"OBORO-VZP-LEAF-V1:"` + `4 B` `source_id` + `4 B` `r_act` (`= 26 B` header) + `64 B` `LeafSalt` + `8 B` `leaf_index` (`u64`) + `30 B` zero/domain pad (total `128 B` = 1 compression block; `26 B` header + `64 B` salt + `17 B` alignment pad = `+107 B` per [02-field-pcs-and-zk-core.md](02-field-pcs-and-zk-core.md#43-r_0-virtual-zero-padding-vzp-and-slack-packed-fresh-mode)). | Domain-separated hash input; verifier reconstructs deterministically from `(source_id, r_act, leaf_index, salt)`. |

---

## 2. Fixed 16-Byte Wire Header (`ObroHeader` / `ObrmHeader`)

Implemented in `crates/oboro-core/src/wire.rs` (`[v0.1.0]`, locked `Stable` for `v1.0`). Every byte of the 16-byte header is absorbed verbatim into `Transcript512` (`label = b"obro_header"`) before squeezing any challenge.

```text
Offset  Size  Field         Type / Values
0..4    4 B   magic         "OBRO" (0x4F42524F) for .obp | "OBRM" (0x4F42524D) for .obm
4       1 B   version       0x01 (PROTOCOL_VERSION_V1)
5       1 B   profile       ArithmeticProfile (0x01..=0x05)
6       1 B   flags         RegimeFlags bitmask (bits 0..3; bits 4..7 MUST be 0)
7       1 B   reserved      0x00 (MUST be 0x00; non-zero rejected fail-closed)
8..16   8 B   payload_len   u64 LE (MUST equal buf.len() - 16 exactly)
```

### 2.1 `ArithmeticProfile` (`byte 5`)

| Byte | Variant | Field Extension | Semantics & Soundness Profile |
| :--- | :--- | :--- | :--- |
| `0x01` | `ExactCqis12M31WorldB` | `12-M31` (`372b`) | Deterministic `Exact-CQIS` (`0.00%` drift), `GR-4` World B Zero-PoW (`k = 0`, `N_tot <= 520,191`). |
| `0x02` | `ExactCqis16M31Td` | `16-M31` (`496b`) | Deterministic `Exact-CQIS`, `Toom-4`. World B use requires the trace-distance composition bound in [spec03 §1.2](03-pq-qrom-security-accounting.md#12-world-b-rbr-master-bound-and-the-520191-numerator-cap-12-m31). |
| `0x03` | `NativeFp8Ziv` | `12-M31` / `16-M31` | Native `FP8 E4M3` 2-limb exact tile dot product + Ziv single-rounding (`0` spot-checking). |
| `0x04` | `NativeBf16Ziv` | `12-M31` / `16-M31` | Native `BF16 E8M7` 32-bit Ziv truncation window + uniform Kulisch tie-zone carry (`NC-ZivFP-5`). |
| `0x05` | `NativeMxfp4Ziv` | `12-M31` / `16-M31` | Native `MXFP4 E2M1 + E8M0` 1-scalar 32-element `M31` inner product + Ziv carry. |

### 2.2 `RegimeFlags` (`byte 6`)

| Bit | Mask | Constant | `1` Semantics | `0` Semantics |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `0x01` | `M_CACHED` | `Regime M-Cached` (`1.000x` pass, host L0 codeword, `0 B` GPU HBM). | `Regime M-Stream` (`2.000x` causal floor, `0 B` stored codeword). |
| `1` | `0x02` | `B_SYNC` | `Regime B-Sync` lockstep multi-request batch (`B = 1..64`, `1.0 / B` passes/req). | Single request (`B = 1`) or `Regime B-Async` (`2` HBM scans in `196.6 KB` SMEM). |
| `2` | `0x04` | `ACTIVE_MOE` | Contraction-first `(k, j)`-first, `e`-last active-expert MoE proving. | Dense model (Llama 3.1 8B) or full dense fallback. |
| `3` | `0x08` | `ZK_TV0` | Exact `TV = 0` zero-knowledge (`Stele-U + PSC + MaskLedger + 64 B salts`). Mandatory when `VerifyPolicy::require_zk_tv0 == true`. | Non-ZK proof (rejected by default `verify_obp_bytes`). |
| `4..7` | `0xF0` | Reserved | Forbidden — any set bit returns `WireError::InvalidRegimeFlags` (`OBR-WIRE-005`). | Required (`0`). |

---

## 3. `.obp` (`OBRO`) Proof Payload Schema

### 3.1 `v0.1.0` Prototype Single-Matrix Payload Layout (`crates/oboro-verifier/src/lib.rs`)

For exact traceability with the existing workspace, `v0.1.0` serializes the following flat layout after the 16-byte `OBRO` header (single matrix, `B = 1`, `G = 2`, single-level `u_1`, un-deduplicated Merkle paths):

```text
wit_root:         [u8; 64]
digit_claims:     [Ext12M31; 2]                         // 96 B
num_rounds:       u32                                   // <= 30 (log_k)
sumcheck_rounds:  [[Ext12M31; 3]; num_rounds]           // 144 B/round
psc_y_poly:       [Ext12M31; 3]                         // 144 B
delta_ood:        Ext12M31                              // 48 B
u1_d0, u1_d1, u1_model, u1_u: 4 x (len: u32, [Ext12M31; len])
num_openings:     u32                                   // == q_open
openings:         [OpenedColumnPair; num_openings]
  where OpenedColumnPair = {
    query_index:    u32,
    model_column:   (len: u32, [M31; len]),
    model_path:     (salt: [u8; 64], depth: u32, siblings: [[u8; 64]; depth]),
    witness_column: (len: u32, [M31; len]),
    witness_path:   (salt: [u8; 64], depth: u32, siblings: [[u8; 64]; depth]),
  }
```

### 3.2 `v1.0` Canonical 6-Section `.obp` Payload Layout (`RFC-0001`, Target `v0.2..v1.0`)

In `v1.0`, the `payload_len`-byte body immediately following `ObroHeader` consists of 6 length-prefixed canonical sections (`Section 0..5`), parsed sequentially and absorbed into `Transcript512` in strict causal order:

```rust
/// Canonical section envelope framing each of Sections 0..5 in v1.0 .obp proofs.
#[repr(C)]
pub struct SectionHeader {
    pub section_id: u8,    // 0..=5 strictly ascending, no duplicates or skips
    pub flags: u8,         // section-local flags (must be 0 unless specified)
    pub reserved: u16,     // MUST be 0x0000
    pub byte_len: u32,     // exact byte length of section body
}
```

| Section | ID | Normative Contents (Deterministic LE Order) | Causal `Transcript512` Barrier |
| :--- | :--- | :--- | :--- |
| **Section 0: Public Statement Anchor** | `0` | `session_id: [u8; 32]`, `trie_edge_id: [u8; 32]`, `e_epoch: u64`, `batch_size: u16` (`1..=64`), `seq_len: u32`, `moe_submode: u8` (`0x00 = Dense`, `0x01 = MoePrivateZk`, `0x02 = MoeActiveTouch`), `io_mode: u8` (`0x01 = PPub`, `0x02 = PZk`), `ir_static_digest: [u8; 64]`, `lut_digest: [u8; 64]`, `rope_2d_root: [u8; 64]`, `kv_sys_root: [u8; 64]`, `kv_prev_root: [u8; 64]`, `kv_next_root: [u8; 64]`, `io_descriptors` (`P-Pub` token/argmax digest array or `P-ZK` salted IO witness roots). | Absorbed immediately after `ObroHeader` (`StatementHeader`). |
| **Section 1: Phase-1 Witness & Rolling Roots** | `1` | `wit_roots: [[u8; 64]; B]` (`SaltedMerkleTree512` roots for `M_wit`), `kv_delta_roots: Vec<[u8; 64]>` (`DLSM-KV` delta blocks), `rolling_weight_roots: Vec<[u8; 64]>` (active `M_0^{(k)}` cross-epoch binding roots for `P = 64` rotation). | Absorbed strictly before Phase-1 challenges (`Phase1WitnessRoot`). |
| **Section 2: Phase-2 Pre-Challenge Roots** | `2` | `mu_stack_root: [u8; 64]` (`Q49-1r` lookup multiplicities), `m_mpush_root: [u8; 64]` (`LogUp*` vocabulary pushforward), `moe_pushforward_roots: Vec<[u8; 64]>` (Maverick `p_l[0..127]`, `24` roots in `MoePrivateZk` or touched set in `MoeActiveTouch`). | Absorbed strictly before squeezing epoch-shared `(beta, alpha, gamma)` (`GUARDRAIL-1`, `Phase2LookupRoot`). |
| **Section 3: Blinded IOP & `BDT-GKR` Transcripts** | `3` | `stele_u_commitments` (`1 + sum(d_j - 1)` `Ext12M31`/`Ext16M31` scalars per sumcheck), `psc_commitments`, `digit_claims: Vec<Ext>` (`B * G` virtual claims absorbed before `(r_b, beta)` per `R2`/`MF-3`), linear/MoE/attention sumcheck round polynomials, `BDT-GKR` (`k_skip = 3`) layer polynomials, `Shout` / `LogUp*` fraction-tree transcripts, `NC-1342` dual `(orig_point, fin_point)` selector evaluations, `Native-FP` Ziv/Kulisch check transcripts (`0x03..=0x05`). | `digit_claims` absorbed before `(r_b, beta)` (`BatchClaims`); `Stele-U`/`PSC` absorbed before round challenges (`MaskCommitment`). |
| **Section 4: Circle-Ligerito Recursive Fold & Coupled `u_1`** | `4` | `level_roots: Vec<PcsLevelRoot>` (`level_id: u8`, `root: [u8; 64]`, `log_domain: u8`, `q_level: u16`), `coupled_u1_rows` (`u1_model`, `u1_wit`, `u1_u` with `PSC` mask rows folded per `MF-2`), final level polynomial coefficients. | Each `level_roots[k]` advances `PcsLevelRoot { level: k }` before squeezing `q_level` opening indices (`NC-0630`). |
| **Section 5: `Q44` Deduplicated Salted Openings** | `5` | Each RFC-0001 segment begins with `source_id: u32`, `active_rows: u32`, `tree_depth: u8` and `cap_depth: u8`. At depth 23 and cap 11, the frontier occupies 512 bitmap bytes and an 8-byte count. Counted sibling hashes and one counted salt per unique queried leaf precede the flat canonical M31 cells. Indices come from the transcript. | Verified against the expected segment geometry, transcript-derived queries and prior commitment roots. |

---

## 4. `.obm` (`OBRM`) Certified Model Container Schema

### 4.1 `v0.1.0` Prototype `.obm` Layout (`86 B` payload)

In `v0.1.0` (`ObmCertificate` in `crates/oboro-verifier/src/lib.rs`), the 16-byte `OBRM` header is followed by `86 B`:
`rows_j: u32 | cols_k: u32 | log_cols_c: u8 | blowup_bits: u8 | r_rand: u32 | epochs_p: u32 | q_open: u32 | model_root: [u8; 64]`.

### 4.2 `v1.0` Canonical 3-Section `.obm` Layout (`RFC-0001`, Target `v0.2..v0.4`)

Verifiers require **only Sections `0` and `1`** (`< 256 KB` for Llama 3.1 8B; `< 512 KB` for Llama 4 Maverick `400.71B`). `Section 2` (`CodewordShardMap`) is prover-host-local and stripped from verifier-distributed `.obm` manifests (`has_shard_map = 0`).

```rust
pub struct ModelBlueprintDescriptor {              // Section 0 of v1.0 .obm
    pub model_id_hash: [u8; 64],                   // SHA-512 of canonical model_id string
    pub num_layers: u16,                           // 32 (8B) | 48 (Maverick)
    pub dense_layers: u16,                         // 32 | 24
    pub moe_layers: u16,                           // 0  | 24
    pub num_routed_experts: u16,                   // 0  | 128
    pub d_model: u32,                              // 4_096 | 5_120
    pub d_kv: u32,                                 // 1_024 | 1_024
    pub vocab_size: u32,                           // 128_256 | 202_048
    pub vocab_padded: u32,                         // 131_072 | 262_144
    pub num_sources: u32,                          // 226 (8B) | 9_530 (Maverick)
    pub uniform_m0_bits: u8,                       // 18
    pub blowup_bits: u8,                           // 1 (Rate 1/2) | 2 (Rate 1/4)
    pub epochs_p: u32,                             // 64 (rolling rotation window)
    pub r_rand: u32,                               // MUST be odd (even rejected on decode!)
    pub q_cert: u32,                               // Policy 3 D/3 registration queries
    pub q_open: u32,                               // Policy 3 D/3 online opening queries (616 or 360)
}

pub struct SourceRootEntry {                       // Section 1 element
    pub source_id: u32,
    pub layer_idx: u16,                            // 0xFFFF for Emb/Wh
    pub expert_idx: u16,                           // 0xFFFF for dense/shared
    pub rows_j: u32,
    pub cols_k: u32,
    pub active_rows: u32,                          // R_act for r_0 VZP leaf binding
    pub merkle_root: [u8; 64],                     // SHA-512 root of M_{0,tau}^{reg}
}

pub struct CodewordShardEntry {                    // Section 2 element (prover host only)
    pub shard_id: u32,
    pub source_id_start: u32,
    pub source_id_end: u32,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub sha512_checksum: [u8; 64],
    pub uri_utf8: Vec<u8>,                         // <= 512 B relative path / shard URI
}
```

Section `1` additionally embeds the one-shot ZK weight registration proof (`range_8` weight bound + `Policy 3` `q_c` proximity proof) verified once when pinning a checkpoint `.obm`.

---

## 5. `DLSM-KV` Prefix-Trie Block Descriptors (`v0.3`)

Multi-turn decode reuses certified prior KV caches via rectangular `(T_new x T_ctx)` rollover anchored by `kv_sys_root`, `kv_prev_root`, and `kv_next_root` in `.obp` Section `0`:

```rust
pub const KV_BLOCK_ALIGNMENT: usize = 1_024;       // NC-0124 absolute key alignment

pub struct DlsmKvBlockDescriptor {
    pub block_start_key: u32,                      // MUST satisfy block_start_key % 1024 == 0
    pub valid_key_count: u16,                      // 1..=1024 (tail block may be partial)
    pub layer_idx: u16,
    pub attention_kind: u8,                        // 0 = ScaledRoPE, 1 = iRoPE, 2 = NoPE
    pub irope_chunk_id: u32,                       // block_start_key / 8192 (enforces NC-iRoPE-4)
    pub kv_block_root: [u8; 64],                   // Salted SHA-512 root over K/V quantized tiles
    pub parent_trie_edge: [u8; 32],                // Cryptographic parent link in prefix trie
}
```

Invariants enforced by `oboro-moe` and `oboro-verifier`:
1. `NC-0124`: Every full KV summary block MUST satisfy `block_start_key % 1_024 == 0` regardless of whether `T_ctx % 1_024 == 0`.
2. `NC-iRoPE-4`: On Maverick `iRoPE` layers (`layer_idx % 4 != 3`), every attention tile linking query `i` to KV block `b` MUST satisfy `i / 8_192 == b.irope_chunk_id`.

---

## 6. Untrusted-Input DoS and Allocation Bounds

In `v0.1.0`, `Cursor::read_ext12_vec` and `Cursor::read_m31_vec` (`crates/oboro-verifier/src/lib.rs:810-830`) cap `Vec::with_capacity` at `4096` but still loop up to an untrusted `u32` `len` until EOF. Starting in `v0.2` ([RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md)), every decoder MUST validate both (a) `len <= MAX_BOUND` and (b) `len.checked_mul(elem_bytes) <= cursor.remaining()` **before** allocating or looping.

| Decoded Field | Hard Upper Bound | Rationale | Error on Breach |
| :--- | :--- | :--- | :--- |
| Total `.obp` byte buffer | `32 MiB` (`33,554,432 B`) | Exceeds `<= 12.0 MB` Maverick target with `> 2.6x` headroom; matches `WireLimits::default().max_obp_bytes`. | `OBR-WIRE-011` (`PayloadExceedsMaxSize`) |
| Total `.obm` verifier manifest | `2 MiB` (`2,097,152 B`) | Exceeds `< 512 KB` Maverick `SourceRootTable` by `4x`; matches `WireLimits::default().max_obm_bytes`. | `OBR-WIRE-011` (`PayloadExceedsMaxSize`) |
| `sumcheck_rounds.len()` | `30` (`MAX_VARS`) | Matches `sd_tile <= 30` ceiling across `1M` context. | `OBR-WIRE-011` |
| `batch_size` (`B`) | `64` (`1..=64`) | Matches `Regime B-Sync` / `B-Async` design envelope. | `OBR-WIRE-012` |
| `q_open` / `openings.len()` | `8_192` (`>= 1`) | Covers `q_cert = 2,868`, `q_open = 1,369` with headroom; `0` rejected by `UdrError::ZeroOpeningQueries`. | `OBR-PCS-003` (zero queries), `OBR-WIRE-009` (oversized certificate scalar), `OBR-WIRE-011` (oversized proof vector) |
| `u1` row length (`2^log_cols_c`) | `1 << 20` (`1,048,576`) | Exceeds `m_0 = 18` (`262,144`) by `4x`. | `OBR-WIRE-011` |
| `MerkleAuthPath512` depth | `32` | Exceeds `log_domain <= 30` Circle subgroup bound. | `OBR-WIRE-011` |
| `Q44` siblings per segment | `32_768` | RFC-0001 default. The depth-23 schedule with 1,369 openings fits within its tighter analytical bound of 18,476. | `OBR-WIRE-011` |
| `SourceRootTable` entries | `16_384` | Exceeds Maverick `9,530` sources. | `OBR-WIRE-011` |
| `CodewordShardEntry::uri_utf8` | `512 B` | Prevents unbounded path string allocation. | `OBR-WIRE-011` |

---

## 7. Wire Schema Versioning Policy

1. **Header Version (`byte 4`)**: `PROTOCOL_VERSION_V1 = 0x01` governs the 16-byte header layout and canonical primitive rules. Any `version != 0x01` is rejected fail-closed (`WireError::UnsupportedVersion`, `OBR-WIRE-003`).
2. **Transition from `v0.1.0` Prototype Payload to `v1.0` 6-Section Payload**: During `0.x` pre-1.0 development, `v0.1.0` prototype proofs (no `SectionHeader` framing) are superseded in `v0.2` by canonical 6-section `.obp` and 3-section `.obm` framing under `PROTOCOL_VERSION_V1 = 0x01`. No backward compatibility with pre-release `v0.1.0` demo payloads is required once `v0.2` ships; after `v1.0.0`, any breaking payload layout change requires incrementing `PROTOCOL_VERSION` to `0x02` ([16-release-and-versioning.md](16-release-and-versioning.md)).
3. **Unknown Profiles, Flags, or Sections**: Unknown `ArithmeticProfile` bytes, non-zero `flags & 0xF0`, non-zero `reserved` bytes, unknown `section_id`, or trailing unparsed bytes MUST fail closed with zero silent fallback.

---

## 8. Open Questions

- **OPEN QUESTION (Owner: @AbdelStark, Target: `v0.2` / `RFC-0001`)**: Should `Section 5` (`Q44` deduplicated openings) compress repeated `64 B` interior subtree roots across segments sharing identical `source_id` (e.g., `B-Sync` multi-request batching), or keep each segment strictly self-contained for parallel single-segment verification? Default decision is self-contained per-segment verification to maximize parallel CPU verifier throughput (`<= 2.0 s` gate).

---

## 9. References

- [02-field-pcs-and-zk-core.md](02-field-pcs-and-zk-core.md) — `Q44`, `64 B` salts, `r_0` VZP `+107 B` header
- [05-attention-irope-and-kv-cache.md](05-attention-irope-and-kv-cache.md) — `iRoPE`, `NoPE`, `DLSM-KV`
- [08-architecture.md](08-architecture.md) — Crate topology and trust boundaries
- [11-error-model.md](11-error-model.md) — Error codes and failure handling
- [RFC-0001](../rfcs/RFC-0001-wire-formats-obro-obrm.md) — Normative `.obp`/`.obm` framing
