//! Lossless canonical compaction primitives for RFC-0015 succinct rounding proofs (`OBRS` Stage A
//! and `OBRB` Stage B), with zero relaxation of unconditional Policy 3 (`e < D/3`, `<= 2^-360`):
//!
//! 1. **Canonical lookup multiplicity codec (`encode_mu_sparse_compact` /
//!    `decode_mu_sparse_compact`)**: Bijective hybrid codec (`AllZero` / `SparseVarint` /
//!    `Blocked256` with `AllZero`, `DenseBitpack(1..=28)`, and `SparseBlock`) for sorted
//!    `(value: u16, count: u32)` lookup multiplicity tables (`mu_16`, `mu_14`, and Stage B
//!    `mu_bf16`), cutting dense/semi-dense multiplicity payloads by `~79–87%` while enforcing
//!    strict ascending values `< table_len`, positive counts, `sum <= max_total_count`,
//!    canonical ULEB128 varints, zero trailing pad bits, and `encode(decode(bytes)) == bytes`.
//! 2. **Canonical 31-bit `Ext16M31` & `g(1)`-omitted sumcheck/GKR codecs**:
//!    Packs each `Ext16M31` into exactly `62` bytes (`16 * 31 = 496` bits, zero padding bits,
//!    rejecting `M31_PRIME` on every limb) and omits redundant `g(1) = claim - g(0)` from
//!    every cubic (`186` vs `256` B, `-27.3%`) and quadratic (`124` vs `192` B, `-35.4%`)
//!    sumcheck round, reconstructing the exact full polynomial for bit-identical `Transcript512`
//!    replay.
//! 3. **Exact Policy-3 DP witness PCS schedule optimizer (`optimal_witness_pcs_schedule`)**:
//!    Deterministic dynamic program computing the minimum-byte unconditional Policy 3 (`D/3`)
//!    Circle-Ligerito schedule validated fail-closed by `oboro_pcs::udr::RecursivePcsSchedule`.

use super::wire::{check_size, invalid};
use crate::OboroError;
use oboro_core::{Ext16M31 as F, WireCursor, WireError, WireLimits, M31, M31_PRIME};
use oboro_ir::native_fp::carry_collapse::{FractionLayerProof, FractionPair, RangeLookupGkrProof};
use oboro_pcs::udr::{
    optimal_q44_cap_depth, LigeritoLevelSpec, PcsQuerySchedule, PcsSoundnessRegime,
    RecursivePcsSchedule,
};
use oboro_pcs::wire::MAX_OPENINGS;

/// Exact byte length of one canonical 31-bit packed `Ext16M31` (`16 * 31 = 496` bits = `62` B).
pub const EXT16_PACKED_BYTES: usize = 62;

/// Maximum multiplicity table length supported by the canonical `u16`-indexed `mu` codec.
pub const MAX_MU_TABLE_LEN: usize = 65_536;

/// Maximum per-entry count supported by the `1..=28`-bit dense block tags (`2^28 - 1`, covering
/// `MAX_LOOKUP_PARTITION_SIZE = 2^27` with 2x headroom).
pub const MAX_MU_COUNT: u32 = (1u32 << 28) - 1;

const MU_BLOCK_LEN: usize = 256;
const MU_MODE_ALL_ZERO: u8 = 0;
const MU_MODE_SPARSE_VARINT: u8 = 1;
const MU_MODE_BLOCKED256: u8 = 2;

const MU_BTAG_ZERO: u8 = 0;
const MU_BTAG_MAX_BITS: u8 = 28;
const MU_BTAG_SPARSE: u8 = 29;

const MASK31: u64 = 0x7fff_ffff;
const MAX_GKR_DEPTH: usize = 30;

// ===========================================================================
// 1. Canonical lookup multiplicity codec (`mu_16`, `mu_14`, `mu_bf16`)
// ===========================================================================

#[inline]
const fn uleb128_len(mut v: u32) -> usize {
    let mut n = 1usize;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

#[inline]
pub(super) fn write_uleb128(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Read a strictly canonical ULEB128-encoded `u32` (rejects overlong encodings with a trailing
/// zero continuation byte and rejects `u32` overflow on the 5th byte).
#[inline]
pub(super) fn read_uleb128_canon(cur: &mut WireCursor<'_>) -> Result<u32, OboroError> {
    let mut val = 0u32;
    let mut shift = 0u32;
    for byte_idx in 0..5 {
        let b = cur.read_u8()?;
        if byte_idx == 4 && (b & 0xf0) != 0 {
            return Err(invalid("ULEB128 u32 overflow in compact mu stream"));
        }
        if byte_idx > 0 && b == 0 {
            return Err(invalid(
                "noncanonical overlong ULEB128 in compact mu stream",
            ));
        }
        val |= u32::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(invalid("unterminated ULEB128 in compact mu stream"))
}

#[inline]
const fn bit_width_u32(v: u32) -> u8 {
    (32 - v.leading_zeros()) as u8
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MuBlockMode {
    AllZero,
    DenseBitpack(u8),
    SparseBlock,
}

impl MuBlockMode {
    #[inline]
    const fn tag(self) -> u8 {
        match self {
            Self::AllZero => MU_BTAG_ZERO,
            Self::DenseBitpack(b) => b,
            Self::SparseBlock => MU_BTAG_SPARSE,
        }
    }
}

/// Deterministic block-mode selector for one `1..=256`-entry multiplicity block.
/// Ties break toward the smaller tag (`AllZero < DenseBitpack < SparseBlock`).
fn select_mu_block_mode(block: &[u32]) -> (MuBlockMode, usize) {
    let n = block.len();
    let mut max_v = 0u32;
    let mut nz = 0usize;
    let mut sparse_payload = 0usize;
    for &c in block {
        if c != 0 {
            nz += 1;
            if c > max_v {
                max_v = c;
            }
            sparse_payload += 1 + uleb128_len(c - 1);
        }
    }
    if nz == 0 {
        return (MuBlockMode::AllZero, 1);
    }
    let bits = bit_width_u32(max_v);
    let dense_bytes = 1 + (n * usize::from(bits)).div_ceil(8);
    if nz < n {
        let sparse_bytes = 2 + sparse_payload;
        if sparse_bytes < dense_bytes {
            return (MuBlockMode::SparseBlock, sparse_bytes);
        }
    }
    (MuBlockMode::DenseBitpack(bits), dense_bytes)
}

fn sparse_varint_total_bytes(entries: &[(u16, u32)]) -> usize {
    let mut bytes = 1 + 4; // mode tag + u32 count
    let mut prev = 0u32;
    for (i, &(val, cnt)) in entries.iter().enumerate() {
        let gap = if i == 0 {
            u32::from(val)
        } else {
            u32::from(val) - prev - 1
        };
        prev = u32::from(val);
        bytes += uleb128_len(gap) + uleb128_len(cnt - 1);
    }
    bytes
}

fn blocked256_total_bytes(entries: &[(u16, u32)], table_len: usize) -> usize {
    let mut total = 1usize; // mode tag
    let mut idx = 0usize;
    let num_blocks = table_len.div_ceil(MU_BLOCK_LEN);
    let mut buf = [0u32; MU_BLOCK_LEN];
    for blk_i in 0..num_blocks {
        let base = blk_i * MU_BLOCK_LEN;
        let end = (base + MU_BLOCK_LEN).min(table_len);
        let n = end - base;
        if idx >= entries.len() || usize::from(entries[idx].0) >= end {
            total += 1; // AllZero block
            continue;
        }
        buf[..n].fill(0);
        while idx < entries.len() && usize::from(entries[idx].0) < end {
            buf[usize::from(entries[idx].0) - base] = entries[idx].1;
            idx += 1;
        }
        total += select_mu_block_mode(&buf[..n]).1;
    }
    total
}

fn pack_u32_bits(values: &[u32], bits: u32, out: &mut Vec<u8>) {
    let (mut pending, mut used) = (0u64, 0u32);
    for &v in values {
        pending |= u64::from(v) << used;
        used += bits;
        while used >= 8 {
            out.push(pending as u8);
            pending >>= 8;
            used -= 8;
        }
    }
    if used > 0 {
        out.push(pending as u8);
    }
}

fn unpack_u32_bits(cur: &mut WireCursor<'_>, dst: &mut [u32], bits: u32) -> Result<(), OboroError> {
    let payload = cur.read_exact((dst.len() * bits as usize).div_ceil(8))?;
    let mask = (1u64 << bits) - 1;
    let (mut buf, mut avail, mut idx) = (0u64, 0u32, 0usize);
    for slot in dst.iter_mut() {
        while avail < bits {
            buf |= u64::from(payload[idx]) << avail;
            idx += 1;
            avail += 8;
        }
        *slot = (buf & mask) as u32;
        buf >>= bits;
        avail -= bits;
    }
    debug_assert_eq!(idx, payload.len());
    if buf != 0 {
        return Err(invalid("nonzero compact mu dense bit-packed padding"));
    }
    Ok(())
}

fn validate_mu_params(table_len: usize, max_total_count: u64) -> Result<(), OboroError> {
    if !(1..=MAX_MU_TABLE_LEN).contains(&table_len) {
        return Err(invalid("compact mu table_len outside 1..=65536"));
    }
    if max_total_count >= u64::from(M31_PRIME) {
        return Err(invalid("compact mu max_total_count must be < M31_PRIME"));
    }
    Ok(())
}

/// Encode a sorted sparse lookup multiplicity table `(val: u16, count: u32)` into its unique
/// canonical compact byte representation (`encode(decode(bytes)) == bytes`).
pub fn encode_mu_sparse_compact(
    entries: &[(u16, u32)],
    table_len: usize,
    max_total_count: u64,
    cap: usize,
) -> Result<Vec<u8>, OboroError> {
    let mut out = Vec::new();
    encode_mu_sparse_compact_into(entries, table_len, max_total_count, cap, &mut out)?;
    Ok(out)
}

/// Append the unique canonical compact encoding of `entries` into `out`.
pub fn encode_mu_sparse_compact_into(
    entries: &[(u16, u32)],
    table_len: usize,
    max_total_count: u64,
    cap: usize,
    out: &mut Vec<u8>,
) -> Result<(), OboroError> {
    validate_mu_params(table_len, max_total_count)?;
    // Anti-decompression-bomb bound: worst-case raw sparse extent (4 + 6 * len) <= cap.
    let raw_sparse_bytes = 4usize.saturating_add(entries.len().saturating_mul(6));
    check_size(raw_sparse_bytes, cap)?;

    let mut total_count = 0u64;
    let mut prev: Option<u16> = None;
    for &(val, cnt) in entries {
        if usize::from(val) >= table_len {
            return Err(invalid("compact mu entry value exceeds table_len"));
        }
        if prev.is_some_and(|p| val <= p) {
            return Err(invalid("compact mu entries must be strictly ascending"));
        }
        if cnt == 0 || cnt > MAX_MU_COUNT {
            return Err(invalid("compact mu entry count out of 1..=MAX_MU_COUNT"));
        }
        total_count = total_count
            .checked_add(u64::from(cnt))
            .filter(|&s| s <= max_total_count)
            .ok_or_else(|| invalid("compact mu total multiplicity exceeds partition bound"))?;
        prev = Some(val);
    }

    if entries.is_empty() {
        check_size(1, cap)?;
        out.push(MU_MODE_ALL_ZERO);
        return Ok(());
    }

    let sparse_bytes = sparse_varint_total_bytes(entries);
    let blocked_bytes = blocked256_total_bytes(entries, table_len);
    let start = out.len();

    if sparse_bytes <= blocked_bytes {
        check_size(sparse_bytes, cap)?;
        out.reserve(sparse_bytes);
        out.push(MU_MODE_SPARSE_VARINT);
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        let mut last = 0u32;
        for (i, &(val, cnt)) in entries.iter().enumerate() {
            let gap = if i == 0 {
                u32::from(val)
            } else {
                u32::from(val) - last - 1
            };
            last = u32::from(val);
            write_uleb128(gap, out);
            write_uleb128(cnt - 1, out);
        }
        debug_assert_eq!(out.len() - start, sparse_bytes);
    } else {
        check_size(blocked_bytes, cap)?;
        out.reserve(blocked_bytes);
        out.push(MU_MODE_BLOCKED256);
        let num_blocks = table_len.div_ceil(MU_BLOCK_LEN);
        let mut idx = 0usize;
        let mut buf = [0u32; MU_BLOCK_LEN];
        for blk_i in 0..num_blocks {
            let base = blk_i * MU_BLOCK_LEN;
            let end = (base + MU_BLOCK_LEN).min(table_len);
            let n = end - base;
            if idx >= entries.len() || usize::from(entries[idx].0) >= end {
                out.push(MU_BTAG_ZERO);
                continue;
            }
            buf[..n].fill(0);
            while idx < entries.len() && usize::from(entries[idx].0) < end {
                buf[usize::from(entries[idx].0) - base] = entries[idx].1;
                idx += 1;
            }
            let (mode, expected) = select_mu_block_mode(&buf[..n]);
            let bstart = out.len();
            out.push(mode.tag());
            match mode {
                MuBlockMode::AllZero => {}
                MuBlockMode::DenseBitpack(bits) => {
                    pack_u32_bits(&buf[..n], u32::from(bits), out);
                }
                MuBlockMode::SparseBlock => {
                    let nz = buf[..n].iter().filter(|&&c| c != 0).count();
                    out.push((nz - 1) as u8);
                    for (off, &c) in buf[..n].iter().enumerate() {
                        if c != 0 {
                            out.push(off as u8);
                            write_uleb128(c - 1, out);
                        }
                    }
                }
            }
            debug_assert_eq!(out.len() - bstart, expected);
        }
        debug_assert_eq!(out.len() - start, blocked_bytes);
    }
    Ok(())
}

/// Decode a canonical compact lookup multiplicity stream from a `WireCursor`, enforcing strict
/// bijection (`encode(decode(bytes)) == bytes`) and all domain bounds fail-closed.
pub fn read_mu_sparse_compact(
    cur: &mut WireCursor<'_>,
    table_len: usize,
    max_total_count: u64,
) -> Result<Vec<(u16, u32)>, OboroError> {
    validate_mu_params(table_len, max_total_count)?;
    let start_rem = cur.remaining();
    let mode = cur.read_u8()?;
    match mode {
        MU_MODE_ALL_ZERO => Ok(Vec::new()),
        MU_MODE_SPARSE_VARINT => {
            let len = cur.read_u32()? as usize;
            if len == 0 || len > table_len || cur.remaining() < len.saturating_mul(2) {
                return Err(invalid("invalid compact mu SparseVarint entry count"));
            }
            let mut out = Vec::with_capacity(len);
            let mut total_count = 0u64;
            let mut prev = 0u32;
            for i in 0..len {
                let gap = read_uleb128_canon(cur)?;
                let cnt_minus_1 = read_uleb128_canon(cur)?;
                let val_u32 = if i == 0 {
                    gap
                } else {
                    prev.checked_add(1)
                        .and_then(|v| v.checked_add(gap))
                        .ok_or_else(|| invalid("compact mu gap overflow"))?
                };
                if val_u32 as usize >= table_len {
                    return Err(invalid("compact mu decoded value exceeds table_len"));
                }
                let cnt = cnt_minus_1
                    .checked_add(1)
                    .filter(|&c| c <= MAX_MU_COUNT)
                    .ok_or_else(|| invalid("compact mu count exceeds MAX_MU_COUNT"))?;
                total_count = total_count
                    .checked_add(u64::from(cnt))
                    .filter(|&s| s <= max_total_count)
                    .ok_or_else(|| invalid("compact mu total multiplicity exceeds bound"))?;
                prev = val_u32;
                out.push((val_u32 as u16, cnt));
            }
            let consumed = start_rem - cur.remaining();
            if blocked256_total_bytes(&out, table_len) < consumed {
                return Err(invalid(
                    "noncanonical compact mu SparseVarint when Blocked256 is shorter",
                ));
            }
            Ok(out)
        }
        MU_MODE_BLOCKED256 => {
            let num_blocks = table_len.div_ceil(MU_BLOCK_LEN);
            if cur.remaining() < num_blocks {
                return Err(invalid("truncated compact mu Blocked256 stream"));
            }
            let mut out = Vec::new();
            let mut total_count = 0u64;
            let mut buf = [0u32; MU_BLOCK_LEN];
            for blk_i in 0..num_blocks {
                let base = blk_i * MU_BLOCK_LEN;
                let end = (base + MU_BLOCK_LEN).min(table_len);
                let n = end - base;
                let btag = cur.read_u8()?;
                let parsed_mode = match btag {
                    MU_BTAG_ZERO => {
                        continue;
                    }
                    1..=MU_BTAG_MAX_BITS => {
                        unpack_u32_bits(cur, &mut buf[..n], u32::from(btag))?;
                        MuBlockMode::DenseBitpack(btag)
                    }
                    MU_BTAG_SPARSE => {
                        let nz = usize::from(cur.read_u8()?) + 1;
                        if nz >= n {
                            return Err(invalid("noncanonical compact mu SparseBlock count"));
                        }
                        buf[..n].fill(0);
                        let mut prev_off: Option<usize> = None;
                        for _ in 0..nz {
                            let off = usize::from(cur.read_u8()?);
                            if off >= n || prev_off.is_some_and(|p| off <= p) {
                                return Err(invalid("invalid compact mu SparseBlock index"));
                            }
                            let cnt_minus_1 = read_uleb128_canon(cur)?;
                            let cnt = cnt_minus_1
                                .checked_add(1)
                                .filter(|&c| c <= MAX_MU_COUNT)
                                .ok_or_else(|| invalid("compact mu count exceeds MAX_MU_COUNT"))?;
                            buf[off] = cnt;
                            prev_off = Some(off);
                        }
                        MuBlockMode::SparseBlock
                    }
                    _ => return Err(invalid("reserved compact mu block tag")),
                };
                if select_mu_block_mode(&buf[..n]).0 != parsed_mode {
                    return Err(invalid("noncanonical compact mu block mode"));
                }
                for (off, &cnt) in buf[..n].iter().enumerate() {
                    if cnt != 0 {
                        total_count = total_count
                            .checked_add(u64::from(cnt))
                            .filter(|&s| s <= max_total_count)
                            .ok_or_else(|| {
                                invalid("compact mu total multiplicity exceeds bound")
                            })?;
                        out.push(((base + off) as u16, cnt));
                    }
                }
            }
            if out.is_empty() {
                return Err(invalid(
                    "noncanonical empty compact mu Blocked256 (must use AllZero)",
                ));
            }
            let consumed = start_rem - cur.remaining();
            if consumed >= sparse_varint_total_bytes(&out) {
                return Err(invalid(
                    "noncanonical compact mu Blocked256 when SparseVarint is not longer",
                ));
            }
            Ok(out)
        }
        _ => Err(invalid("reserved compact mu global mode tag")),
    }
}

/// Decode a standalone canonical compact multiplicity byte slice (rejecting trailing bytes).
pub fn decode_mu_sparse_compact(
    bytes: &[u8],
    table_len: usize,
    max_total_count: u64,
    cap: usize,
) -> Result<Vec<(u16, u32)>, OboroError> {
    check_size(bytes.len(), cap)?;
    let mut cur = WireCursor::new(bytes);
    let out = read_mu_sparse_compact(&mut cur, table_len, max_total_count)?;
    cur.ensure_empty(None)?;
    Ok(out)
}

// ===========================================================================
// 2. Canonical 31-bit `Ext16M31` & `g(1)`-omitted sumcheck/GKR codecs
// ===========================================================================

#[inline]
fn pack_eight_m31(v: &[M31; 8], out: &mut Vec<u8>) {
    let (v0, v1, v2, v3) = (
        u64::from(v[0].value()),
        u64::from(v[1].value()),
        u64::from(v[2].value()),
        u64::from(v[3].value()),
    );
    let (v4, v5, v6, v7) = (
        u64::from(v[4].value()),
        u64::from(v[5].value()),
        u64::from(v[6].value()),
        u64::from(v[7].value()),
    );
    let w0 = v0 | (v1 << 31) | (v2 << 62);
    let w1 = (v2 >> 2) | (v3 << 29) | (v4 << 60);
    let w2 = (v4 >> 4) | (v5 << 27) | (v6 << 58);
    let w3 = (v6 >> 6) | (v7 << 25);
    out.extend_from_slice(&w0.to_le_bytes());
    out.extend_from_slice(&w1.to_le_bytes());
    out.extend_from_slice(&w2.to_le_bytes());
    out.extend_from_slice(&w3.to_le_bytes()[..7]);
}

#[inline]
fn unpack_eight_m31(chunk: &[u8]) -> Result<[M31; 8], OboroError> {
    let w0 = u64::from_le_bytes(chunk[0..8].try_into().expect("8 bytes"));
    let w1 = u64::from_le_bytes(chunk[8..16].try_into().expect("8 bytes"));
    let w2 = u64::from_le_bytes(chunk[16..24].try_into().expect("8 bytes"));
    let mut last = [0u8; 8];
    last[..7].copy_from_slice(&chunk[24..31]);
    let w3 = u64::from_le_bytes(last);
    let raw = [
        (w0 & MASK31) as u32,
        ((w0 >> 31) & MASK31) as u32,
        (((w0 >> 62) | (w1 << 2)) & MASK31) as u32,
        ((w1 >> 29) & MASK31) as u32,
        (((w1 >> 60) | (w2 << 4)) & MASK31) as u32,
        ((w2 >> 27) & MASK31) as u32,
        (((w2 >> 58) | (w3 << 6)) & MASK31) as u32,
        ((w3 >> 25) & MASK31) as u32,
    ];
    if (raw[0] == M31_PRIME)
        | (raw[1] == M31_PRIME)
        | (raw[2] == M31_PRIME)
        | (raw[3] == M31_PRIME)
        | (raw[4] == M31_PRIME)
        | (raw[5] == M31_PRIME)
        | (raw[6] == M31_PRIME)
        | (raw[7] == M31_PRIME)
    {
        return Err(WireError::NonCanonicalM31 { raw: M31_PRIME }.into());
    }
    Ok([
        M31::new(raw[0]),
        M31::new(raw[1]),
        M31::new(raw[2]),
        M31::new(raw[3]),
        M31::new(raw[4]),
        M31::new(raw[5]),
        M31::new(raw[6]),
        M31::new(raw[7]),
    ])
}

/// Write one canonical `Ext16M31` in exactly `62` bytes (`16 * 31` bits, zero padding bits).
#[inline]
pub fn write_ext16_packed31(v: F, out: &mut Vec<u8>) {
    let limbs = v.to_m31_limbs();
    let lo: [M31; 8] = limbs[0..8].try_into().expect("8 limbs");
    let hi: [M31; 8] = limbs[8..16].try_into().expect("8 limbs");
    pack_eight_m31(&lo, out);
    pack_eight_m31(&hi, out);
}

/// Read one canonical `Ext16M31` from `62` bytes, rejecting `M31_PRIME` (`0x7fff_ffff`) on any
/// limb fail-closed.
#[inline]
pub fn read_ext16_packed31(cur: &mut WireCursor<'_>) -> Result<F, OboroError> {
    let bytes = cur.read_exact(EXT16_PACKED_BYTES)?;
    let lo = unpack_eight_m31(&bytes[0..31])?;
    let hi = unpack_eight_m31(&bytes[31..62])?;
    let mut all = [M31::ZERO; 16];
    all[0..8].copy_from_slice(&lo);
    all[8..16].copy_from_slice(&hi);
    Ok(F::from_m31_limbs(all))
}

/// Serialize a full `RangeLookupGkrProof` using canonical 31-bit packed `Ext16M31` (`62 B/scalar`),
/// `u8` layer depth (`<= 30`), and omitted per-layer round counts (enforcing `layers[d].rounds.len() == d`).
pub fn write_gkr_packed31(
    proof: &RangeLookupGkrProof,
    out: &mut Vec<u8>,
) -> Result<(), OboroError> {
    if proof.layers.len() > MAX_GKR_DEPTH {
        return Err(invalid("packed GKR layer depth exceeds 30"));
    }
    write_ext16_packed31(proof.root.num, out);
    write_ext16_packed31(proof.root.den, out);
    out.push(proof.layers.len() as u8);
    for (d, layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len() != d {
            return Err(invalid("packed GKR layer round count differs from depth"));
        }
        for round in &layer.rounds {
            for &v in round {
                write_ext16_packed31(v, out);
            }
        }
        write_ext16_packed31(layer.children[0].num, out);
        write_ext16_packed31(layer.children[0].den, out);
        write_ext16_packed31(layer.children[1].num, out);
        write_ext16_packed31(layer.children[1].den, out);
    }
    Ok(())
}

/// Parse a 31-bit packed `RangeLookupGkrProof` fail-closed (enforcing `layer_count <= 30`, exact
/// `d` rounds per layer, pre-allocation remaining-bytes check, and canonical `M31` limbs).
pub fn read_gkr_packed31(cur: &mut WireCursor<'_>) -> Result<RangeLookupGkrProof, OboroError> {
    let root = FractionPair {
        num: read_ext16_packed31(cur)?,
        den: read_ext16_packed31(cur)?,
    };
    let layer_count = usize::from(cur.read_u8()?);
    if layer_count > MAX_GKR_DEPTH {
        return Err(invalid("packed GKR layer depth exceeds 30"));
    }
    let total_rounds = layer_count * layer_count.saturating_sub(1) / 2;
    let expected_rem = total_rounds * 4 * EXT16_PACKED_BYTES + layer_count * 4 * EXT16_PACKED_BYTES;
    if cur.remaining() < expected_rem {
        return Err(invalid("truncated packed GKR payload"));
    }
    let mut layers = Vec::with_capacity(layer_count);
    for d in 0..layer_count {
        let mut rounds = Vec::with_capacity(d);
        for _ in 0..d {
            rounds.push([
                read_ext16_packed31(cur)?,
                read_ext16_packed31(cur)?,
                read_ext16_packed31(cur)?,
                read_ext16_packed31(cur)?,
            ]);
        }
        let c0 = FractionPair {
            num: read_ext16_packed31(cur)?,
            den: read_ext16_packed31(cur)?,
        };
        let c1 = FractionPair {
            num: read_ext16_packed31(cur)?,
            den: read_ext16_packed31(cur)?,
        };
        layers.push(FractionLayerProof {
            rounds,
            children: [c0, c1],
        });
    }
    Ok(RangeLookupGkrProof { root, layers })
}

/// Compact degree-3 sumcheck round storing `[g(0), g(2), g(3)]` (`186` B packed vs `256` B raw,
/// `-27.34%`). `g(1) = claim - g(0)` is reconstructed deterministically during replay for a
/// bit-identical `Transcript512`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactCubicRound(pub [F; 3]);

impl CompactCubicRound {
    pub const PACKED_BYTES: usize = 3 * EXT16_PACKED_BYTES;

    /// Strip `g(1)` after verifying `round[0] + round[1] == claim` fail-closed.
    #[inline]
    pub fn from_full_checked(round: [F; 4], claim: F) -> Result<Self, OboroError> {
        if round[0] + round[1] != claim {
            return Err(invalid(
                "cubic sumcheck round violates g(0) + g(1) == claim",
            ));
        }
        Ok(Self([round[0], round[2], round[3]]))
    }

    /// Reconstruct the full `[g(0), g(1), g(2), g(3)]` polynomial from the running `claim`.
    #[inline]
    pub fn to_full(self, claim: F) -> [F; 4] {
        [self.0[0], claim - self.0[0], self.0[1], self.0[2]]
    }

    #[inline]
    pub fn write_packed31(self, out: &mut Vec<u8>) {
        for v in self.0 {
            write_ext16_packed31(v, out);
        }
    }

    #[inline]
    pub fn read_packed31(cur: &mut WireCursor<'_>) -> Result<Self, OboroError> {
        Ok(Self([
            read_ext16_packed31(cur)?,
            read_ext16_packed31(cur)?,
            read_ext16_packed31(cur)?,
        ]))
    }
}

/// Compact degree-2 sumcheck round storing `[g(0), g(2)]` (`124` B packed vs `192` B raw,
/// `-35.42%`). `g(1) = claim - g(0)` is reconstructed deterministically during replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactQuadRound(pub [F; 2]);

impl CompactQuadRound {
    pub const PACKED_BYTES: usize = 2 * EXT16_PACKED_BYTES;

    /// Strip `g(1)` after verifying `round[0] + round[1] == claim` fail-closed.
    #[inline]
    pub fn from_full_checked(round: [F; 3], claim: F) -> Result<Self, OboroError> {
        if round[0] + round[1] != claim {
            return Err(invalid(
                "quadratic sumcheck round violates g(0) + g(1) == claim",
            ));
        }
        Ok(Self([round[0], round[2]]))
    }

    /// Reconstruct the full `[g(0), g(1), g(2)]` polynomial from the running `claim`.
    #[inline]
    pub fn to_full(self, claim: F) -> [F; 3] {
        [self.0[0], claim - self.0[0], self.0[1]]
    }

    #[inline]
    pub fn write_packed31(self, out: &mut Vec<u8>) {
        write_ext16_packed31(self.0[0], out);
        write_ext16_packed31(self.0[1], out);
    }

    #[inline]
    pub fn read_packed31(cur: &mut WireCursor<'_>) -> Result<Self, OboroError> {
        Ok(Self([read_ext16_packed31(cur)?, read_ext16_packed31(cur)?]))
    }
}

/// Compact representation of one GKR binary-fraction tree layer (`g(1)` omitted on every round,
/// 31-bit packed `Ext16M31`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactFractionLayerProof {
    pub rounds: Vec<CompactCubicRound>,
    pub children: [FractionPair; 2],
}

/// Compact representation of a `RangeLookupGkrProof` (`~27.3%` smaller on cubic rounds + `3.1%`
/// smaller on roots/children, preserving bit-identical `Transcript512` replay).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactRangeLookupGkrProof {
    pub root: FractionPair,
    pub layers: Vec<CompactFractionLayerProof>,
}

impl CompactRangeLookupGkrProof {
    /// Convert a proved `RangeLookupGkrProof` into compact wire representation (omitting `g(1)`
    /// per round; layer round-count invariant `layers[d].rounds.len() == d` enforced fail-closed).
    pub fn from_full(proof: &RangeLookupGkrProof) -> Result<Self, OboroError> {
        if proof.layers.len() > MAX_GKR_DEPTH {
            return Err(invalid("compact GKR layer depth exceeds 30"));
        }
        let mut layers = Vec::with_capacity(proof.layers.len());
        for (d, layer) in proof.layers.iter().enumerate() {
            if layer.rounds.len() != d {
                return Err(invalid("compact GKR layer round count differs from depth"));
            }
            let rounds = layer
                .rounds
                .iter()
                .map(|r| CompactCubicRound([r[0], r[2], r[3]]))
                .collect();
            layers.push(CompactFractionLayerProof {
                rounds,
                children: layer.children,
            });
        }
        Ok(Self {
            root: proof.root,
            layers,
        })
    }

    /// Serialize into canonical compact 31-bit `Ext16M31` wire bytes (omitting per-layer round
    /// lengths since layer `d` ALWAYS has exactly `d` rounds!).
    pub fn write_packed31(&self, out: &mut Vec<u8>) -> Result<(), OboroError> {
        if self.layers.len() > MAX_GKR_DEPTH {
            return Err(invalid("compact GKR layer depth exceeds 30"));
        }
        write_ext16_packed31(self.root.num, out);
        write_ext16_packed31(self.root.den, out);
        out.push(self.layers.len() as u8);
        for (d, layer) in self.layers.iter().enumerate() {
            if layer.rounds.len() != d {
                return Err(invalid("compact GKR layer round count differs from depth"));
            }
            for &round in &layer.rounds {
                round.write_packed31(out);
            }
            write_ext16_packed31(layer.children[0].num, out);
            write_ext16_packed31(layer.children[0].den, out);
            write_ext16_packed31(layer.children[1].num, out);
            write_ext16_packed31(layer.children[1].den, out);
        }
        Ok(())
    }

    /// Parse a canonical compact 31-bit GKR proof fail-closed.
    pub fn read_packed31(cur: &mut WireCursor<'_>) -> Result<Self, OboroError> {
        let root = FractionPair {
            num: read_ext16_packed31(cur)?,
            den: read_ext16_packed31(cur)?,
        };
        let layer_count = usize::from(cur.read_u8()?);
        if layer_count > MAX_GKR_DEPTH {
            return Err(invalid("compact GKR layer depth exceeds 30"));
        }
        let total_rounds = layer_count * layer_count.saturating_sub(1) / 2;
        let expected_rem =
            total_rounds * CompactCubicRound::PACKED_BYTES + layer_count * 4 * EXT16_PACKED_BYTES;
        if cur.remaining() < expected_rem {
            return Err(invalid("truncated compact GKR payload"));
        }
        let mut layers = Vec::with_capacity(layer_count);
        for d in 0..layer_count {
            let mut rounds = Vec::with_capacity(d);
            for _ in 0..d {
                rounds.push(CompactCubicRound::read_packed31(cur)?);
            }
            let c0 = FractionPair {
                num: read_ext16_packed31(cur)?,
                den: read_ext16_packed31(cur)?,
            };
            let c1 = FractionPair {
                num: read_ext16_packed31(cur)?,
                den: read_ext16_packed31(cur)?,
            };
            layers.push(CompactFractionLayerProof {
                rounds,
                children: [c0, c1],
            });
        }
        Ok(Self { root, layers })
    }
}

// ===========================================================================
// 3. Exact Policy-3 DP witness PCS schedule optimizer
// ===========================================================================

fn expected_distinct_leaves(depth: u32, q: usize) -> f64 {
    let n = (1u64 << depth) as f64;
    n * (1.0 - (1.0 - 1.0 / n).powi(q as i32))
}

fn expected_q44_siblings(depth: u32, q: usize) -> f64 {
    let n = (1u64 << depth) as f64;
    let mut total = 0.0;
    for h in 0..depth {
        let s = (1u64 << h) as f64;
        let p0 = (1.0 - s / n).powi(q as i32);
        let p00 = (1.0 - (2.0 * s) / n).powi(q as i32);
        total += ((1u64 << (depth - h)) as f64) * (p0 - p00);
    }
    total
}

fn expected_compact_level_bytes(
    is_l0: bool,
    num_cols: usize,
    h_len: usize,
    log_rows: u32,
    log_cols: u32,
    blowup_bits: u32,
    q_queries: usize,
) -> f64 {
    let depth = log_cols + blowup_bits;
    let leaves = expected_distinct_leaves(depth, q_queries);
    let siblings = expected_q44_siblings(depth, q_queries);
    let col_bytes = if is_l0 {
        (num_cols * h_len * 31).div_ceil(8)
    } else {
        ((1usize << log_rows) * 16 * 31).div_ceil(8)
    };
    let overhead = if is_l0 {
        0.0
    } else {
        64.0 + (3 * log_rows as usize * 64) as f64
    };
    leaves * (col_bytes + 64) as f64 + siblings * 64.0 + overhead
}

/// Compute a deterministic, minimum-expected-byte Circle-Ligerito witness PCS schedule subject to
/// unconditional Policy 3 (`e < D/3`, `<= 2^{-per_tile_target_bits}`, enforcing `>= 360` bits
/// fail-closed via `RecursivePcsSchedule::validate::<Ext16M31>()`).
///
/// Recommended defaults for 336-tile Llama 3.1 8B sessions:
/// - `max_l0_log_cols = 20` (portable `MAX_U1_LOG_COLS`, or `22` for wide-witness `c22`)
/// - `max_hi_blowup_bits = 3` (keeps L1+ FFTs small while cutting recursive openings by `8–20%`)
/// - `per_tile_target_bits = 372` (`336 * 2^-372 < 2^-363.6 << 2^-360`)
pub fn optimal_witness_pcs_schedule(
    num_cols: usize,
    padded_rows: usize,
    base_source_id: u32,
    max_l0_log_cols: u32,
    max_hi_blowup_bits: u32,
    per_tile_target_bits: u32,
) -> Result<(Vec<LigeritoLevelSpec>, Vec<u32>), OboroError> {
    optimal_witness_pcs_schedule_with_l0_blowup(
        num_cols,
        padded_rows,
        base_source_id,
        max_l0_log_cols,
        2,
        max_hi_blowup_bits,
        per_tile_target_bits,
    )
}

/// Recommended Stage B v3 uncertified Policy-3 witness PCS schedule (`max_l0_blowup_bits = 3`,
/// `max_hi_blowup_bits = 3`, `per_tile_target_bits = 368` -> `<= 2^-362` across 64 chunks << `2^-360`,
/// strictly `L0CodewordMode::Uncertified` `far_ratio` on EVERY level `L0..L_k`).
pub fn stage_b_v3_witness_pcs_schedule(
    num_cols: usize,
    padded_rows: usize,
    base_source_id: u32,
) -> Result<(Vec<LigeritoLevelSpec>, Vec<u32>), OboroError> {
    optimal_witness_pcs_schedule_with_l0_blowup(
        num_cols.max(1),
        padded_rows.max(1),
        base_source_id,
        20,
        3,
        3,
        368,
    )
}

/// DP optimizer for minimum-expected-byte **uncertified** (`far_ratio` + proximity) Policy-3
/// witness Circle-Ligerito schedules with explicit `max_l0_blowup_bits` (`1..=4`) and
/// `max_hi_blowup_bits` (`1..=4`). Every candidate is verified fail-closed via
/// `RecursivePcsSchedule::validate::<F>()` (unconditionally `L0CodewordMode::Uncertified`).
pub fn optimal_witness_pcs_schedule_with_l0_blowup(
    num_cols: usize,
    padded_rows: usize,
    base_source_id: u32,
    max_l0_log_cols: u32,
    max_l0_blowup_bits: u32,
    max_hi_blowup_bits: u32,
    per_tile_target_bits: u32,
) -> Result<(Vec<LigeritoLevelSpec>, Vec<u32>), OboroError> {
    if num_cols == 0 || padded_rows == 0 {
        return Err(invalid("empty witness PCS dimensions"));
    }
    if per_tile_target_bits < 360 {
        return Err(invalid(
            "witness PCS target_bits must be at least 360 (Policy 3 floor)",
        ));
    }
    if !(3..=24).contains(&max_l0_log_cols)
        || !(1..=4).contains(&max_l0_blowup_bits)
        || !(1..=4).contains(&max_hi_blowup_bits)
    {
        return Err(invalid("invalid witness PCS optimizer search bounds"));
    }
    let max_active_rows = WireLimits::default().max_active_rows as usize;
    let n = padded_rows.next_power_of_two().ilog2();
    let col_bits = num_cols.next_power_of_two().ilog2();
    // Add 4 bits of per-level union slack (supports up to 9 levels with room to spare).
    let level_target = per_tile_target_bits.saturating_add(4);

    // Precompute exact Policy-3 far-word query counts for (c, b) via oboro-pcs::udr.
    let mut q_table = [[0usize; 5]; 25];
    for (c, row) in q_table.iter_mut().enumerate().skip(2) {
        for (b, slot) in row.iter_mut().enumerate().skip(1) {
            if c + b > 26 {
                continue;
            }
            if let Ok(sched) = PcsQuerySchedule::compute(
                PcsSoundnessRegime::UnconditionalPolicy3Udr,
                1usize << c,
                1usize << (c + b),
                level_target,
            ) {
                if sched.q_cert <= MAX_OPENINGS {
                    *slot = sched.q_cert;
                }
            }
        }
    }

    // Bottom-up DP over suffix levels (L1..Lk): dp[levels_left][prev_c] = (min_bytes, tail_specs).
    type TailEntry = (f64, Vec<(u32, u32, u32, usize)>);
    let mut dp: Vec<Vec<Option<TailEntry>>> = vec![vec![None; 25]; 8];
    for (prev_c, slot) in dp[0].iter_mut().enumerate().take(9).skip(2) {
        *slot = Some((((1usize << prev_c) * 64) as f64, Vec::new()));
    }
    for lvls_left in 1..=7 {
        for prev_c in 2..=24usize {
            let mut best: Option<TailEntry> = if prev_c <= 8 {
                Some((((1usize << prev_c) * 64) as f64, Vec::new()))
            } else {
                None
            };
            let max_r = (prev_c - 2).min(6);
            for r in 1..=max_r {
                // Ext16 rows at L1+: (1 << r) * 16 M31 physical rows must fit WireLimits.
                if (1usize << (r + 4)) > max_active_rows {
                    continue;
                }
                let nc = prev_c - r;
                for (b, &q) in q_table[nc]
                    .iter()
                    .enumerate()
                    .take(max_hi_blowup_bits as usize + 1)
                    .skip(1)
                {
                    if q == 0 {
                        continue;
                    }
                    let Some((sub_cost, ref sub_path)) = dp[lvls_left - 1][nc] else {
                        continue;
                    };
                    let cost = expected_compact_level_bytes(
                        false, num_cols, 0, r as u32, nc as u32, b as u32, q,
                    ) + sub_cost;
                    let better = match &best {
                        None => true,
                        Some((best_c, _)) => cost + 1e-6 < *best_c,
                    };
                    if better {
                        let mut path = Vec::with_capacity(1 + sub_path.len());
                        path.push((r as u32, nc as u32, b as u32, q));
                        path.extend_from_slice(sub_path);
                        best = Some((cost, path));
                    }
                }
            }
            dp[lvls_left][prev_c] = best;
        }
    }

    // Search valid L0 + mandatory L1..Lk combinations (`levels.len() >= 2`).
    let mut best_full: Option<(f64, Vec<LigeritoLevelSpec>)> = None;
    let c0_lo = n.saturating_sub(8).clamp(3, max_l0_log_cols);
    let c0_hi = n.min(max_l0_log_cols).max(3);
    for c0 in c0_lo..=c0_hi {
        let hi_bits = n.saturating_sub(c0);
        let r0 = col_bits + hi_bits;
        if (1usize << r0) > max_active_rows {
            continue;
        }
        for b0 in 1..=max_l0_blowup_bits {
            let q0 = q_table[c0 as usize][b0 as usize];
            if q0 == 0 || c0 + b0 > 24 {
                continue;
            }
            let c0_cost =
                expected_compact_level_bytes(true, num_cols, 1usize << hi_bits, r0, c0, b0, q0);
            let max_r1 = (c0 as usize).saturating_sub(2).min(6);
            for r1 in 1..=max_r1 {
                if (1usize << (r1 + 4)) > max_active_rows {
                    continue;
                }
                let c1 = c0 as usize - r1;
                for (b1, &q1) in q_table[c1]
                    .iter()
                    .enumerate()
                    .take(max_hi_blowup_bits as usize + 1)
                    .skip(1)
                {
                    if q1 == 0 {
                        continue;
                    }
                    let Some((tail_cost, ref tail_path)) = dp[6][c1] else {
                        continue;
                    };
                    let l1_cost = expected_compact_level_bytes(
                        false, num_cols, 0, r1 as u32, c1 as u32, b1 as u32, q1,
                    );
                    let total = c0_cost + l1_cost + tail_cost;
                    let is_better = match &best_full {
                        None => true,
                        Some((best_c, _)) => total + 1e-6 < *best_c,
                    };
                    if !is_better {
                        continue;
                    }
                    let cap_for = optimal_q44_cap_depth;
                    let mut levels = Vec::with_capacity(2 + tail_path.len());
                    levels.push(LigeritoLevelSpec {
                        level: 0,
                        log_rows: r0,
                        log_cols: c0,
                        blowup_bits: b0,
                        cap_depth: cap_for(c0 + b0),
                        q_queries: q0,
                    });
                    levels.push(LigeritoLevelSpec {
                        level: 1,
                        log_rows: r1 as u32,
                        log_cols: c1 as u32,
                        blowup_bits: b1 as u32,
                        cap_depth: cap_for(c1 as u32 + b1 as u32),
                        q_queries: q1,
                    });
                    for (idx, &(r, c, b, q)) in tail_path.iter().enumerate() {
                        levels.push(LigeritoLevelSpec {
                            level: (2 + idx) as u8,
                            log_rows: r,
                            log_cols: c,
                            blowup_bits: b,
                            cap_depth: cap_for(c + b),
                            q_queries: q,
                        });
                    }
                    // Fail-closed Policy 3 validation via oboro-pcs::udr before accepting candidate!
                    let check = RecursivePcsSchedule {
                        regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
                        target_bits: per_tile_target_bits,
                        levels: levels.clone(),
                    };
                    if check.validate::<F>().is_ok() {
                        best_full = Some((total, levels));
                    }
                }
            }
        }
    }

    let (_, levels) =
        best_full.ok_or_else(|| invalid("no Policy-3 witness PCS schedule found within bounds"))?;
    let source_ids = (0..levels.len())
        .map(|i| base_source_id.wrapping_add(i as u32))
        .collect();
    Ok((levels, source_ids))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip_mu(entries: &[(u16, u32)], table_len: usize) -> Vec<u8> {
        let cap = 4 << 20;
        let max_tot = u64::from(M31_PRIME - 1);
        let enc = encode_mu_sparse_compact(entries, table_len, max_tot, cap).unwrap();
        let dec = decode_mu_sparse_compact(&enc, table_len, max_tot, cap).unwrap();
        assert_eq!(dec, entries);
        let reenc = encode_mu_sparse_compact(&dec, table_len, max_tot, cap).unwrap();
        assert_eq!(reenc, enc);
        enc
    }

    #[test]
    fn mu_codec_roundtrips_and_bijects_all_modes_and_table_sizes() {
        // 1. Empty -> AllZero (1 B)
        let f_empty = roundtrip_mu(&[], 65_536);
        assert_eq!(f_empty, [MU_MODE_ALL_ZERO]);

        // 2. Ultra-sparse (5 entries in 65,536) -> SparseVarint
        let sparse = vec![
            (0, 1),
            (17, 500),
            (32_768, 100_000),
            (65_279, 2),
            (65_535, 1),
        ];
        let f_sparse = roundtrip_mu(&sparse, 65_536);
        assert_eq!(f_sparse[0], MU_MODE_SPARSE_VARINT);

        // 3. Dense 16,384 table (mimicking mu_14) -> Blocked256
        let dense14: Vec<(u16, u32)> = (0..16_384u16)
            .map(|i| (i, 1 + (u32::from(i) % 15)))
            .collect();
        let f_dense14 = roundtrip_mu(&dense14, 16_384);
        assert_eq!(f_dense14[0], MU_MODE_BLOCKED256);
        assert!(f_dense14.len() < 10_000, "got {} B", f_dense14.len());

        // 4. Ragged table_len (Stage B bf16_cell_lut = 65,280 = 255 * 256, plus non-multiple 300, 1, 7)
        for table_len in [1usize, 7, 255, 256, 257, 300, 16_384, 65_280] {
            let mut entries = Vec::new();
            for i in (0..table_len).step_by(3) {
                let cnt = 1 + ((i * 7) % 100) as u32;
                entries.push((i as u16, cnt));
            }
            roundtrip_mu(&entries, table_len);
        }

        // 5. Extreme count = MAX_MU_COUNT (2^28 - 1)
        roundtrip_mu(&[(0, MAX_MU_COUNT)], 1);
        roundtrip_mu(&[(12, MAX_MU_COUNT), (255, 1)], 256);
    }

    #[test]
    fn ext16_packed31_and_compact_rounds_exact_bijection() {
        let mut limbs = [M31::ZERO; 16];
        for (i, slot) in limbs.iter_mut().enumerate() {
            *slot = M31::new(if i == 15 {
                M31_PRIME - 1
            } else {
                (i as u32) * 134_217_727 + 7
            });
        }
        let a = F::from_m31_limbs(limbs);
        let b = a * a + F::ONE;
        let c = b * a;
        let claim = a + b;

        let mut buf = Vec::new();
        write_ext16_packed31(a, &mut buf);
        assert_eq!(buf.len(), EXT16_PACKED_BYTES);
        let mut cur = WireCursor::new(&buf);
        assert_eq!(read_ext16_packed31(&mut cur).unwrap(), a);
        cur.ensure_empty(None).unwrap();

        let cc = CompactCubicRound::from_full_checked([a, b, c, a + c], claim).unwrap();
        assert_eq!(cc.to_full(claim), [a, b, c, a + c]);
        let mut cbuf = Vec::new();
        cc.write_packed31(&mut cbuf);
        assert_eq!(cbuf.len(), CompactCubicRound::PACKED_BYTES);
        let mut ccur = WireCursor::new(&cbuf);
        assert_eq!(CompactCubicRound::read_packed31(&mut ccur).unwrap(), cc);
        ccur.ensure_empty(None).unwrap();

        let cq = CompactQuadRound::from_full_checked([a, b, c], claim).unwrap();
        assert_eq!(cq.to_full(claim), [a, b, c]);
        let mut qbuf = Vec::new();
        cq.write_packed31(&mut qbuf);
        assert_eq!(qbuf.len(), CompactQuadRound::PACKED_BYTES);
        let mut qcur = WireCursor::new(&qbuf);
        assert_eq!(CompactQuadRound::read_packed31(&mut qcur).unwrap(), cq);
        qcur.ensure_empty(None).unwrap();
    }

    #[test]
    fn optimal_witness_schedule_satisfies_policy3_across_all_tile_scales() {
        for (cols, log_rows) in [
            (15usize, 12u32),
            (15, 15),
            (15, 17),
            (15, 18),
            (15, 25),
            (15, 27),
            (20, 25),
        ] {
            let (levels, ids) =
                optimal_witness_pcs_schedule(cols, 1usize << log_rows, 500, 20, 3, 372).unwrap();
            assert_eq!(levels.len(), ids.len());
            assert!(levels.len() >= 2 && levels.len() <= 9);
            let check = RecursivePcsSchedule {
                regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
                target_bits: 372,
                levels,
            };
            check.validate::<F>().unwrap();
        }
    }
}
