//! Lossless OBPC v3 hybrid representation of the public signed diagonal matrix.
//!
//! Each position's signed diagonal matrix is partitioned into row blocks of at
//! most `BLOCK_ROWS = 256` consecutive output rows, traversed column-major by
//! increasing diagonal index `s`. Each `i32` sum is mapped to unsigned zigzag
//! form `z = ((x as u32) << 1) ^ ((x >> 31) as u32)` and encoded with the
//! unique canonical mode chosen by `select_block_mode`:
//!
//! - `tag == 0`: All-zero column block (`1` byte; valid iff all `z_i == 0`).
//! - `tag in 1..=32`: Raw fixed-width bit-packing (`bits = tag`; minimal width).
//! - `tag in 33..=64`: Patched-Index PFOR (`low = tag - 33`; `exc_count + 2 <= ceil(n/8)`).
//! - `tag in 65..=96`: Patched-Bitmap PFOR (`low = tag - 65`; `exc_count + 1 >= ceil(n/8)`).
//! - `tag in 97..=128`: Split-Stream Escaped Rice (`k = tag - 97`, `Q_ESC = 8`).
//! - `tag >= 129`: Reserved and rejected fail-closed.
//!
//! Tie-breaking is deterministic and total (`Raw < PFOR(smallest low) <
//! EscapedRice(k0 < k1)`), and the decoder checks every structural invariant
//! plus `wire_tag == select_block_mode(decoded).tag()`, guaranteeing an exact
//! bijection between canonical OBPC v3 frames and decoded diagonal matrices.

use super::{wire::invalid, OboroError};
use oboro_core::WireCursor;

pub(super) const BLOCK_ROWS: usize = 256;
const RICE_Q_ESC: u32 = 8;
const TAG_PFOR_IDX_BASE: u8 = 33;
const TAG_PFOR_BMP_BASE: u8 = 65;
const TAG_RICE_BASE: u8 = 97;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockMode {
    Zero,
    Raw { bits: u8 },
    PforIndex { low: u8, high_bits: u8 },
    PforBitmap { low: u8, high_bits: u8 },
    EscapedRice { k: u8, esc_bits: u8, n_esc: u16 },
}

impl BlockMode {
    #[inline]
    const fn tag(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::Raw { bits } => bits,
            Self::PforIndex { low, .. } => TAG_PFOR_IDX_BASE + low,
            Self::PforBitmap { low, .. } => TAG_PFOR_BMP_BASE + low,
            Self::EscapedRice { k, .. } => TAG_RICE_BASE + k,
        }
    }
}

#[inline]
const fn zigzag(x: i32) -> u32 {
    ((x as u32) << 1) ^ ((x >> 31) as u32)
}

#[inline]
const fn unzigzag(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

#[inline]
const fn bit_width(v: u32) -> u32 {
    u32::BITS - v.leading_zeros()
}

#[inline]
fn eval_rice_single(vals: &[u32], k: u32) -> (usize, usize) {
    let (mut ub, mut n_esc) = (0u32, 0u32);
    for &v in vals {
        let q = v >> k;
        ub += q.min(RICE_Q_ESC - 1) + 1;
        n_esc += u32::from(q >= RICE_Q_ESC);
    }
    (ub as usize, n_esc as usize)
}

#[inline]
fn eval_rice_pair(vals: &[u32], k0: u32) -> ((usize, usize), (usize, usize)) {
    let (mut ub0, mut n_esc0) = (0u32, 0u32);
    let (mut ub1, mut n_esc1) = (0u32, 0u32);
    for &v in vals {
        let q0 = v >> k0;
        ub0 += q0.min(RICE_Q_ESC - 1) + 1;
        n_esc0 += u32::from(q0 >= RICE_Q_ESC);
        let q1 = q0 >> 1;
        ub1 += q1.min(RICE_Q_ESC - 1) + 1;
        n_esc1 += u32::from(q1 >= RICE_Q_ESC);
    }
    (
        (ub0 as usize, n_esc0 as usize),
        (ub1 as usize, n_esc1 as usize),
    )
}

/// Deterministic canonical mode selector shared by encoder and decoder.
///
/// Exact byte-length tie-breaking order:
/// 1. `Raw` beats `PFOR` and `EscapedRice` on equal byte length.
/// 2. Within `PFOR`, smaller `low` wins ties; Index vs Bitmap is disjoint by
///    `exc_count + 1 >= ceil(n / 8)` (Bitmap) vs `exc_count + 2 <= ceil(n / 8)` (Index).
/// 3. `PFOR` beats `EscapedRice` on equal byte length.
/// 4. Within `EscapedRice`, `k0` beats `k1` on equal byte length.
fn select_block_mode(vals: &[u32], max_val: u32, sum: u64, hist: &[u16; 33]) -> (BlockMode, usize) {
    let n = vals.len();
    let max_bits = bit_width(max_val);
    if max_bits == 0 {
        return (BlockMode::Zero, 1);
    }
    let mut best = BlockMode::Raw {
        bits: max_bits as u8,
    };
    let mut best_bytes = 1 + (n * max_bits as usize).div_ceil(8);

    // PFOR sweep over ascending low in 0..max_bits so smaller `low` wins ties.
    let bitmap_bytes = n.div_ceil(8);
    let mut exc_count = n;
    for low in 0..max_bits {
        exc_count -= usize::from(hist[low as usize]);
        if exc_count == 0 || exc_count >= n {
            continue;
        }
        let high_bits = bit_width((max_val >> low) - 1) as usize;
        let low_bytes = (n * low as usize).div_ceil(8);
        let high_bytes = (exc_count * high_bits).div_ceil(8);
        let (mode, bytes) = if exc_count + 1 >= bitmap_bytes {
            (
                BlockMode::PforBitmap {
                    low: low as u8,
                    high_bits: high_bits as u8,
                },
                2 + low_bytes + bitmap_bytes + high_bytes,
            )
        } else {
            (
                BlockMode::PforIndex {
                    low: low as u8,
                    high_bits: high_bits as u8,
                },
                3 + low_bytes + exc_count + high_bytes,
            )
        };
        if bytes < best_bytes {
            best_bytes = bytes;
            best = mode;
        }
    }

    // Split-Stream Escaped Rice (Q_ESC = 8), evaluating deterministic (k0, k1).
    let mean = (sum / n as u64) as u32;
    let k0 = bit_width(((u64::from(mean) * 177) / 256) as u32)
        .saturating_sub(1)
        .min(max_bits - 1);
    let k1 = (k0 + 1).min(max_bits - 1);
    // Sound lower bound for k0 (and k1 >= k0): 1 tag + low_bytes + >= n unary bits.
    let rice_lb = 1 + (n * k0 as usize).div_ceil(8) + bitmap_bytes;
    if rice_lb < best_bytes {
        if k0 == k1 {
            let (ub, n_esc) = eval_rice_single(vals, k0);
            let (esc_bits, esc_bytes) = if n_esc == 0 {
                (0u8, 0usize)
            } else {
                let eb = bit_width((max_val >> k0) - RICE_Q_ESC) as u8;
                (eb, 1 + (n_esc * usize::from(eb)).div_ceil(8))
            };
            let bytes = 1 + (n * k0 as usize).div_ceil(8) + ub.div_ceil(8) + esc_bytes;
            if bytes < best_bytes {
                best_bytes = bytes;
                best = BlockMode::EscapedRice {
                    k: k0 as u8,
                    esc_bits,
                    n_esc: n_esc as u16,
                };
            }
        } else {
            let ((ub0, n_esc0), (ub1, n_esc1)) = eval_rice_pair(vals, k0);
            let (eb0, eb0_bytes) = if n_esc0 == 0 {
                (0u8, 0usize)
            } else {
                let eb = bit_width((max_val >> k0) - RICE_Q_ESC) as u8;
                (eb, 1 + (n_esc0 * usize::from(eb)).div_ceil(8))
            };
            let bytes0 = 1 + (n * k0 as usize).div_ceil(8) + ub0.div_ceil(8) + eb0_bytes;
            if bytes0 < best_bytes {
                best_bytes = bytes0;
                best = BlockMode::EscapedRice {
                    k: k0 as u8,
                    esc_bits: eb0,
                    n_esc: n_esc0 as u16,
                };
            }
            let (eb1, eb1_bytes) = if n_esc1 == 0 {
                (0u8, 0usize)
            } else {
                let eb = bit_width((max_val >> k1) - RICE_Q_ESC) as u8;
                (eb, 1 + (n_esc1 * usize::from(eb)).div_ceil(8))
            };
            let bytes1 = 1 + (n * k1 as usize).div_ceil(8) + ub1.div_ceil(8) + eb1_bytes;
            if bytes1 < best_bytes {
                best_bytes = bytes1;
                best = BlockMode::EscapedRice {
                    k: k1 as u8,
                    esc_bits: eb1,
                    n_esc: n_esc1 as u16,
                };
            }
        }
    }

    (best, best_bytes)
}

#[inline]
fn select_mode_from_vals(vals: &[u32]) -> BlockMode {
    let mut max_val = 0u32;
    let mut sum = 0u64;
    let mut h0 = [0u16; 33];
    let mut h1 = [0u16; 33];
    let mut pairs = vals.chunks_exact(2);
    for pair in &mut pairs {
        let (a, b) = (pair[0], pair[1]);
        max_val = max_val.max(a).max(b);
        sum += u64::from(a) + u64::from(b);
        h0[bit_width(a) as usize] += 1;
        h1[bit_width(b) as usize] += 1;
    }
    for &v in pairs.remainder() {
        max_val = max_val.max(v);
        sum += u64::from(v);
        h0[bit_width(v) as usize] += 1;
    }
    for i in 0..33 {
        h0[i] += h1[i];
    }
    select_block_mode(vals, max_val, sum, &h0).0
}

// Each group contributes at most 56 bits. With up to seven pending bits,
// the join and the byte-aligned shift both fit in one u64.
#[inline]
fn pack_groups<const N: usize>(
    packed: &mut [u8],
    mut at: usize,
    values: &[u32],
    bits: u32,
) -> usize {
    let mask = u32::MAX >> (32 - bits);
    let (mut pending, mut used) = (0u64, 0u32);
    let mut groups = values.chunks_exact(N);
    for group in &mut groups {
        let mut chunk = 0u64;
        for (i, &v) in group.iter().enumerate() {
            chunk |= u64::from(v & mask) << (i as u32 * bits);
        }
        pending |= chunk << used;
        used += bits * N as u32;
        packed[at..at + 8].copy_from_slice(&pending.to_le_bytes());
        let whole = used >> 3;
        at += whole as usize;
        pending >>= whole << 3;
        used &= 7;
    }
    for &v in groups.remainder() {
        pending |= u64::from(v & mask) << used;
        used += bits;
    }
    if used > 0 {
        packed[at..at + 8].copy_from_slice(&pending.to_le_bytes());
    }
    at + (used as usize).div_ceil(8)
}

#[inline]
fn pack_low_bits_into(packed: &mut [u8], at: usize, values: &[u32], bits: u32) -> usize {
    match bits {
        0 => at,
        1..=7 => pack_groups::<8>(packed, at, values, bits),
        8..=14 => pack_groups::<4>(packed, at, values, bits),
        15..=18 => pack_groups::<3>(packed, at, values, bits),
        19..=28 => pack_groups::<2>(packed, at, values, bits),
        _ => pack_groups::<1>(packed, at, values, bits),
    }
}

fn unpack_fixed(cur: &mut WireCursor<'_>, dst: &mut [u32], bits: u32) -> Result<u32, OboroError> {
    if bits == 0 {
        dst.fill(0);
        return Ok(0);
    }
    let payload = cur.read_exact((dst.len() * bits as usize).div_ceil(8))?;
    let mask = (1u64 << bits) - 1;
    let mut union = 0u32;
    let mut bit_pos = 0usize;
    let mut i = 0usize;
    let n = dst.len();
    if bits <= 14 {
        let b2 = 2 * bits;
        let b3 = 3 * bits;
        let b4 = (4 * bits) as usize;
        while i + 4 <= n {
            let byte_pos = bit_pos >> 3;
            if byte_pos + 8 > payload.len() {
                break;
            }
            let word = u64::from_le_bytes(
                payload[byte_pos..byte_pos + 8]
                    .try_into()
                    .expect("eight bytes"),
            ) >> (bit_pos & 7);
            let v0 = (word & mask) as u32;
            let v1 = ((word >> bits) & mask) as u32;
            let v2 = ((word >> b2) & mask) as u32;
            let v3 = ((word >> b3) & mask) as u32;
            dst[i] = v0;
            dst[i + 1] = v1;
            dst[i + 2] = v2;
            dst[i + 3] = v3;
            union |= v0 | v1 | v2 | v3;
            bit_pos += b4;
            i += 4;
        }
    } else if bits <= 28 {
        let b2 = (2 * bits) as usize;
        while i + 2 <= n {
            let byte_pos = bit_pos >> 3;
            if byte_pos + 8 > payload.len() {
                break;
            }
            let word = u64::from_le_bytes(
                payload[byte_pos..byte_pos + 8]
                    .try_into()
                    .expect("eight bytes"),
            ) >> (bit_pos & 7);
            let v0 = (word & mask) as u32;
            let v1 = ((word >> bits) & mask) as u32;
            dst[i] = v0;
            dst[i + 1] = v1;
            union |= v0 | v1;
            bit_pos += b2;
            i += 2;
        }
    }
    let mut byte_pos = bit_pos >> 3;
    let bit_off = (bit_pos & 7) as u32;
    let mut buffer = if byte_pos < payload.len() {
        u64::from(payload[byte_pos]) >> bit_off
    } else {
        0
    };
    let mut used = if byte_pos < payload.len() {
        byte_pos += 1;
        8 - bit_off
    } else {
        0
    };
    while i < n {
        while used < bits {
            let byte = payload[byte_pos];
            byte_pos += 1;
            buffer |= u64::from(byte) << used;
            used += 8;
        }
        let value = (buffer & mask) as u32;
        dst[i] = value;
        union |= value;
        buffer >>= bits;
        used -= bits;
        i += 1;
    }
    if buffer != 0 || byte_pos != payload.len() {
        return Err(invalid("nonzero OBPC bit-packed padding"));
    }
    Ok(union)
}

#[inline]
fn gather(block: &[i32], width: usize, column: usize, vals: &mut [u32]) -> (BlockMode, usize) {
    // All-zero diagonals only emit a tag. Their scratch values are never read.
    if block.chunks_exact(width).all(|row| row[column] == 0) {
        return (BlockMode::Zero, 1);
    }
    let mut max_val = 0u32;
    let mut sum = 0u64;
    let mut h0 = [0u16; 33];
    let mut h1 = [0u16; 33];
    let mut row_pairs = block.chunks_exact(2 * width);
    let mut dst_pairs = vals.chunks_exact_mut(2);
    for (dst_p, row_p) in (&mut dst_pairs).zip(&mut row_pairs) {
        let a = zigzag(row_p[column]);
        let b = zigzag(row_p[width + column]);
        dst_p[0] = a;
        dst_p[1] = b;
        max_val = max_val.max(a).max(b);
        sum += u64::from(a) + u64::from(b);
        h0[bit_width(a) as usize] += 1;
        h1[bit_width(b) as usize] += 1;
    }
    if let Some(dst_rem) = dst_pairs.into_remainder().first_mut() {
        let z = zigzag(row_pairs.remainder()[column]);
        *dst_rem = z;
        max_val = max_val.max(z);
        sum += u64::from(z);
        h0[bit_width(z) as usize] += 1;
    }
    for i in 0..33 {
        h0[i] += h1[i];
    }
    select_block_mode(vals, max_val, sum, &h0)
}

/// Append OBPC v3 encoded blocks for one position's diagonal matrix.
/// Returns `false` early if appending exceeds `budget`, letting the caller emit v1.
pub(super) fn write(dst: &mut Vec<u8>, sums: &[i32], width: usize, budget: usize) -> bool {
    // Max canonical block is Raw 32-bit: 1 + 4 * 256 = 1025 B, plus 8-byte store slack.
    let mut packed = [0u8; 1 + 4 * BLOCK_ROWS + 16];
    let mut values = [0u32; BLOCK_ROWS];
    let mut scratch_vals = [0u32; BLOCK_ROWS];
    let mut scratch_idx = [0u8; BLOCK_ROWS];

    for block in sums.chunks(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        let vals = &mut values[..rows];
        for column in 0..width {
            let (mode, expected_bytes) = gather(block, width, column, vals);
            let end = match mode {
                BlockMode::Zero => {
                    packed[0] = 0;
                    1
                }
                BlockMode::Raw { bits } => {
                    packed[0] = bits;
                    pack_low_bits_into(&mut packed, 1, vals, u32::from(bits))
                }
                BlockMode::PforIndex { low, high_bits } => {
                    let low_u32 = u32::from(low);
                    let mut exc = 0usize;
                    for (r, &v) in vals.iter().enumerate() {
                        let q = v >> low_u32;
                        if q != 0 {
                            scratch_idx[exc] = r as u8;
                            scratch_vals[exc] = q - 1;
                            exc += 1;
                        }
                    }
                    packed[0] = mode.tag();
                    packed[1] = exc as u8;
                    packed[2] = high_bits;
                    let mut at = pack_low_bits_into(&mut packed, 3, vals, low_u32);
                    packed[at..at + exc].copy_from_slice(&scratch_idx[..exc]);
                    at += exc;
                    pack_low_bits_into(&mut packed, at, &scratch_vals[..exc], u32::from(high_bits))
                }
                BlockMode::PforBitmap { low, high_bits } => {
                    let low_u32 = u32::from(low);
                    let bitmap_bytes = rows.div_ceil(8);
                    packed[0] = mode.tag();
                    packed[1] = high_bits;
                    let bmp_start = pack_low_bits_into(&mut packed, 2, vals, low_u32);
                    packed[bmp_start..bmp_start + bitmap_bytes].fill(0);
                    let mut exc = 0usize;
                    for (r, &v) in vals.iter().enumerate() {
                        let q = v >> low_u32;
                        if q != 0 {
                            packed[bmp_start + (r >> 3)] |= 1u8 << (r & 7);
                            scratch_vals[exc] = q - 1;
                            exc += 1;
                        }
                    }
                    let at = bmp_start + bitmap_bytes;
                    pack_low_bits_into(&mut packed, at, &scratch_vals[..exc], u32::from(high_bits))
                }
                BlockMode::EscapedRice { k, esc_bits, n_esc } => {
                    let k_u32 = u32::from(k);
                    packed[0] = mode.tag();
                    let mut at = pack_low_bits_into(&mut packed, 1, vals, k_u32);
                    let (mut pending, mut used) = (0u64, 0u32);
                    let mut esc_written = 0usize;
                    let tail: &[u32] = if n_esc == 0 {
                        // Each pair contributes two stop bits in at most 16 bits.
                        let pair = |x: u32, y: u32| {
                            let a = x >> k_u32;
                            let len = a + (y >> k_u32) + 2;
                            ((1u64 << a) | (1u64 << (len - 1)), len)
                        };
                        let quads = vals.chunks_exact(4);
                        let tail = quads.remainder();
                        for q in quads {
                            let (lo, l) = pair(q[0], q[1]);
                            let (hi, h) = pair(q[2], q[3]);
                            pending |= (lo | (hi << l)) << used;
                            used += l + h;
                            packed[at..at + 8].copy_from_slice(&pending.to_le_bytes());
                            at += (used >> 3) as usize;
                            pending >>= used & !7;
                            used &= 7;
                        }
                        tail
                    } else {
                        vals
                    };
                    for &v in tail {
                        let q = v >> k_u32;
                        if q < RICE_Q_ESC {
                            pending |= 1u64 << (used + q);
                            used += q + 1;
                        } else {
                            used += RICE_Q_ESC;
                            scratch_vals[esc_written] = q - RICE_Q_ESC;
                            esc_written += 1;
                        }
                        if used >= 56 {
                            packed[at..at + 8].copy_from_slice(&pending.to_le_bytes());
                            at += 7;
                            pending >>= 56;
                            used -= 56;
                        }
                    }
                    if used > 0 {
                        packed[at..at + 8].copy_from_slice(&pending.to_le_bytes());
                        at += (used as usize).div_ceil(8);
                    }
                    debug_assert_eq!(esc_written, usize::from(n_esc));
                    if esc_written > 0 {
                        packed[at] = esc_bits;
                        at += 1;
                        at = pack_low_bits_into(
                            &mut packed,
                            at,
                            &scratch_vals[..esc_written],
                            u32::from(esc_bits),
                        );
                    }
                    at
                }
            };
            debug_assert_eq!(end, expected_bytes);
            dst.extend_from_slice(&packed[..end]);
            if dst.len() >= budget {
                return false;
            }
        }
    }
    true
}

/// Decode one OBPC v3 position diagonal matrix into a reusable caller buffer,
/// enforcing all structural invariants and canonical mode selection.
pub(super) fn read_into(
    cur: &mut WireCursor<'_>,
    rows: usize,
    width: usize,
    dst: &mut Vec<i32>,
) -> Result<(), OboroError> {
    let total = rows
        .checked_mul(width)
        .ok_or_else(|| invalid("OBPC diagonal dimension overflow"))?;
    dst.resize(total, 0);
    if total == 0 {
        return Ok(());
    }
    let mut vals = [0u32; BLOCK_ROWS];
    let mut aux_vals = [0u32; BLOCK_ROWS];
    let mut aux_idx = [0u8; BLOCK_ROWS];

    for block in dst.chunks_mut(BLOCK_ROWS * width) {
        let n = block.len() / width;
        let bitmap_bytes = n.div_ceil(8);
        let z = &mut vals[..n];
        for column in 0..width {
            let tag = cur.read_u8()?;
            if tag == 0 {
                for row in block.chunks_exact_mut(width) {
                    row[column] = 0;
                }
                continue;
            }
            if tag <= 32 {
                let bits = u32::from(tag);
                let union = unpack_fixed(cur, z, bits)?;
                if bit_width(union) != bits {
                    return Err(invalid("noncanonical OBPC raw block width"));
                }
            } else if tag < TAG_PFOR_BMP_BASE {
                let low = u32::from(tag - TAG_PFOR_IDX_BASE);
                let exc_count = usize::from(cur.read_u8()?);
                let high_bits = u32::from(cur.read_u8()?);
                if exc_count == 0
                    || exc_count >= n
                    || exc_count + 2 > bitmap_bytes
                    || high_bits > 32 - low
                {
                    return Err(invalid("invalid OBPC PFOR-Index header"));
                }
                unpack_fixed(cur, z, low)?;
                let indices = cur.read_exact(exc_count)?;
                let mut prev: Option<usize> = None;
                for &idx_byte in indices {
                    let idx = usize::from(idx_byte);
                    if idx >= n || prev.is_some_and(|p| idx <= p) {
                        return Err(invalid("noncanonical OBPC PFOR-Index positions"));
                    }
                    prev = Some(idx);
                }
                let highs = &mut aux_vals[..exc_count];
                let high_union = unpack_fixed(cur, highs, high_bits)?;
                if bit_width(high_union) != high_bits {
                    return Err(invalid("noncanonical OBPC PFOR-Index high width"));
                }
                for (&idx_byte, &h) in indices.iter().zip(highs.iter()) {
                    let shifted = (u64::from(h) + 1) << low;
                    if shifted > u64::from(u32::MAX) {
                        return Err(invalid("OBPC PFOR-Index value overflows u32"));
                    }
                    z[usize::from(idx_byte)] |= shifted as u32;
                }
            } else if tag < TAG_RICE_BASE {
                let low = u32::from(tag - TAG_PFOR_BMP_BASE);
                let high_bits = u32::from(cur.read_u8()?);
                if high_bits > 32 - low {
                    return Err(invalid("invalid OBPC PFOR-Bitmap header"));
                }
                unpack_fixed(cur, z, low)?;
                let bitmap = cur.read_exact(bitmap_bytes)?;
                let rem_bits = n & 7;
                if rem_bits != 0 && (bitmap[bitmap_bytes - 1] >> rem_bits) != 0 {
                    return Err(invalid("nonzero OBPC PFOR-Bitmap padding"));
                }
                let mut exc_count = 0usize;
                for (byte_i, &b) in bitmap.iter().enumerate() {
                    let mut m = b;
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        aux_idx[exc_count] = ((byte_i << 3) + bit) as u8;
                        exc_count += 1;
                        m &= m - 1;
                    }
                }
                if exc_count == 0 || exc_count >= n || exc_count + 1 < bitmap_bytes {
                    return Err(invalid("noncanonical OBPC PFOR-Bitmap exception count"));
                }
                let highs = &mut aux_vals[..exc_count];
                let high_union = unpack_fixed(cur, highs, high_bits)?;
                if bit_width(high_union) != high_bits {
                    return Err(invalid("noncanonical OBPC PFOR-Bitmap high width"));
                }
                for (&idx_byte, &h) in aux_idx[..exc_count].iter().zip(highs.iter()) {
                    let shifted = (u64::from(h) + 1) << low;
                    if shifted > u64::from(u32::MAX) {
                        return Err(invalid("OBPC PFOR-Bitmap value overflows u32"));
                    }
                    z[usize::from(idx_byte)] |= shifted as u32;
                }
            } else if tag <= TAG_RICE_BASE + 31 {
                let k = u32::from(tag - TAG_RICE_BASE);
                unpack_fixed(cur, z, k)?;
                let rem = cur.remaining_bytes();
                let mut byte_idx = 0usize;
                let mut buf = 0u64;
                let mut avail = 0u32;
                let mut bits_consumed = 0usize;
                let mut n_esc = 0usize;
                for (r, slot) in z.iter_mut().enumerate() {
                    if avail < RICE_Q_ESC {
                        let consumed_bytes = bits_consumed >> 3;
                        if consumed_bytes + 8 <= rem.len() {
                            let bit_off = bits_consumed & 7;
                            let word = u64::from_le_bytes(
                                rem[consumed_bytes..consumed_bytes + 8]
                                    .try_into()
                                    .expect("eight-byte chunk"),
                            );
                            buf = word >> bit_off;
                            byte_idx = consumed_bytes + 8;
                            avail = 64 - bit_off as u32;
                        } else if byte_idx + 4 <= rem.len() {
                            let word = u32::from_le_bytes(
                                rem[byte_idx..byte_idx + 4]
                                    .try_into()
                                    .expect("four-byte chunk"),
                            );
                            buf |= u64::from(word) << avail;
                            byte_idx += 4;
                            avail += 32;
                        } else {
                            while avail < RICE_Q_ESC && byte_idx < rem.len() {
                                buf |= u64::from(rem[byte_idx]) << avail;
                                byte_idx += 1;
                                avail += 8;
                            }
                        }
                    }
                    if avail == 0 {
                        return Err(invalid("truncated OBPC Rice unary stream"));
                    }
                    let tz = buf.trailing_zeros();
                    if tz >= RICE_Q_ESC {
                        if avail < RICE_Q_ESC {
                            return Err(invalid("truncated OBPC Rice unary escape"));
                        }
                        buf >>= RICE_Q_ESC;
                        avail -= RICE_Q_ESC;
                        bits_consumed += RICE_Q_ESC as usize;
                        aux_idx[n_esc] = r as u8;
                        n_esc += 1;
                    } else {
                        let take = tz + 1;
                        if avail < take {
                            return Err(invalid("truncated OBPC Rice unary code"));
                        }
                        let shifted = u64::from(tz) << k;
                        if shifted > u64::from(u32::MAX) {
                            return Err(invalid("OBPC Rice quotient overflows u32"));
                        }
                        *slot |= shifted as u32;
                        buf >>= take;
                        avail -= take;
                        bits_consumed += take as usize;
                    }
                }
                let unary_bytes = bits_consumed.div_ceil(8);
                let rem_bits = bits_consumed & 7;
                if rem_bits != 0 && (rem[unary_bytes - 1] >> rem_bits) != 0 {
                    return Err(invalid("nonzero OBPC Rice unary padding"));
                }
                cur.read_exact(unary_bytes)?;
                if n_esc > 0 {
                    let esc_bits = u32::from(cur.read_u8()?);
                    if esc_bits > 32 - k {
                        return Err(invalid("invalid OBPC Rice escape width"));
                    }
                    let escs = &mut aux_vals[..n_esc];
                    let esc_union = unpack_fixed(cur, escs, esc_bits)?;
                    if bit_width(esc_union) != esc_bits {
                        return Err(invalid("noncanonical OBPC Rice escape width"));
                    }
                    for (&idx_byte, &e) in aux_idx[..n_esc].iter().zip(escs.iter()) {
                        let shifted = (u64::from(e) + u64::from(RICE_Q_ESC)) << k;
                        if shifted > u64::from(u32::MAX) {
                            return Err(invalid("OBPC Rice escape overflows u32"));
                        }
                        z[usize::from(idx_byte)] |= shifted as u32;
                    }
                }
            } else {
                return Err(invalid("reserved OBPC diagonal block tag"));
            }

            if select_mode_from_vals(z).tag() != tag {
                return Err(invalid("noncanonical OBPC diagonal block mode"));
            }
            for (row, &val) in block.chunks_exact_mut(width).zip(z.iter()) {
                row[column] = unzigzag(val);
            }
        }
    }
    Ok(())
}

// The device rank prefix stores unsigned zigzag codes. For a binary
// block, Rice and bitmap PFOR cannot beat raw. Sparse indices win
// exactly when two header bytes plus the ones cost less than the bits.
// The caller supplies a zeroed block and decodes other modes normally.
#[cfg(feature = "proving")]
pub(super) fn read_binary(
    cur: &mut WireCursor<'_>,
    block: &mut [u16],
) -> Result<Option<usize>, OboroError> {
    let width = block.len().div_ceil(8);
    let ones = match cur.remaining_bytes() {
        [0, ..] => {
            cur.read_u8()?;
            0
        }
        [1, ..] => {
            cur.read_u8()?;
            let bits = cur.read_exact(width)?;
            let mut count = 0;
            for (dst, &byte) in block.chunks_mut(8).zip(bits) {
                if dst.len() < 8 && byte >> dst.len() != 0 {
                    return Err(invalid("nonzero OBPC padding"));
                }
                count += byte.count_ones() as usize;
                for (i, rank) in dst.iter_mut().enumerate() {
                    *rank = u16::from((byte >> i) & 1);
                }
            }
            if count == 0 || count + 2 < width {
                return Err(invalid("noncanonical OBPC binary block"));
            }
            count
        }
        [TAG_PFOR_IDX_BASE, count, 0, ..] => {
            let count = usize::from(*count);
            if count == 0 || count + 2 >= width {
                return Err(invalid("noncanonical OBPC binary block"));
            }
            cur.read_exact(3)?;
            let mut next = 0;
            for &index in cur.read_exact(count)? {
                let i = usize::from(index);
                if i < next || i >= block.len() {
                    return Err(invalid("noncanonical OBPC PFOR-Index positions"));
                }
                block[i] = 1;
                next = i + 1;
            }
            count
        }
        _ => return Ok(None),
    };
    Ok(Some(ones))
}

pub(super) fn read(
    cur: &mut WireCursor<'_>,
    rows: usize,
    width: usize,
) -> Result<Vec<i32>, OboroError> {
    let mut sums = Vec::new();
    read_into(cur, rows, width, &mut sums)?;
    Ok(sums)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip_and_check_bijection(sums: &[i32], rows: usize, width: usize) -> Vec<u8> {
        let mut encoded = Vec::new();
        assert!(write(&mut encoded, sums, width, usize::MAX));
        let mut cur = WireCursor::new(&encoded);
        let decoded = read(&mut cur, rows, width).unwrap();
        assert_eq!(cur.remaining(), 0);
        assert_eq!(decoded, sums);

        // Verify read_into overwrites stale non-zero scratch (including all-zero columns).
        let mut dirty = vec![0x5a5a_5a5a; rows * width + 7];
        let mut cur2 = WireCursor::new(&encoded);
        read_into(&mut cur2, rows, width, &mut dirty).unwrap();
        assert_eq!(cur2.remaining(), 0);
        assert_eq!(dirty, sums);

        encoded
    }

    #[test]
    fn grouped_packing_matches_each_bit_and_clears_the_tail() {
        let values: Vec<_> = (0..256u32).map(|i| !i.wrapping_mul(0x9e37_79b9)).collect();
        for bits in 0..=32usize {
            let mut reference = vec![0u8; 1024];
            for n in 0..=values.len() {
                if n != 0 {
                    for bit in 0..bits {
                        let j = (n - 1) * bits + bit;
                        reference[j / 8] |= (((values[n - 1] >> bit) & 1) as u8) << (j % 8);
                    }
                }
                let mut out = [0xff; 1 + 1024 + 8];
                let end = pack_low_bits_into(&mut out, 1, &values[..n], bits as u32);
                assert_eq!(out[0], 0xff);
                assert_eq!(end, 1 + (n * bits).div_ceil(8));
                assert_eq!(&out[1..end], &reference[..end - 1], "bits={bits} rows={n}");
            }
        }
    }

    #[test]
    fn rice_stop_bits_cross_word_boundaries_and_allow_ragged_groups() {
        for n in 252..=256 {
            let mut codes: Vec<_> = [0u32, 0, 1, 2].into_iter().cycle().take(n).collect();
            // Each maximal group contributes 32 bits after seven pending bits.
            codes[4..12].fill(7);
            let mut want = vec![TAG_RICE_BASE];
            let mut bit = 0;
            for &q in &codes {
                bit += q as usize;
                want.resize(2 + bit / 8, 0);
                want[1 + bit / 8] |= 1 << (bit % 8);
                bit += 1;
            }
            let sums: Vec<_> = codes.into_iter().map(unzigzag).collect();
            assert_eq!(roundtrip_and_check_bijection(&sums, n, 1), want);
        }
    }

    #[test]
    fn zero_diagonal_after_nonzero_respects_the_exact_budget() {
        let sums = [1, 0].repeat(BLOCK_ROWS);
        let packed = roundtrip_and_check_bijection(&sums, BLOCK_ROWS, 2);
        assert_eq!(packed.last(), Some(&0));
        assert!(!write(&mut Vec::new(), &sums, 2, packed.len()));
        assert!(write(&mut Vec::new(), &sums, 2, packed.len() + 1));
    }

    #[test]
    fn raw_packed_bytes_match_bitwise_reference() {
        // Uniform full-width data where Raw is strictly canonical.
        for bits in 1..=32u32 {
            let mask = u32::MAX >> (32 - bits);
            for rows in [1usize, 2, 7, 16, 31, 127, 128, 255, 256] {
                let mut sums = Vec::with_capacity(rows);
                for row in 0..rows {
                    // Alternate high-bit values so Raw always beats PFOR and Rice.
                    let value = if row % 2 == 0 {
                        mask
                    } else {
                        mask & ((1u32 << (bits - 1)) | (row as u32 & mask))
                    };
                    sums.push(unzigzag(value));
                }
                let encoded = roundtrip_and_check_bijection(&sums, rows, 1);
                if encoded[0] == bits as u8 {
                    let mut expected = vec![0; 1 + (rows * bits as usize).div_ceil(8)];
                    expected[0] = bits as u8;
                    for (row, &s) in sums.iter().enumerate() {
                        let value = zigzag(s);
                        for bit in 0..bits as usize {
                            let j = row * bits as usize + bit;
                            expected[1 + j / 8] |= (((value >> bit) & 1) as u8) << (j % 8);
                        }
                    }
                    assert_eq!(encoded, expected, "bits={bits} rows={rows}");
                    let last = expected.len() - 1;
                    assert!(read(&mut WireCursor::new(&expected[..last]), rows, 1).is_err());
                    if (rows * bits as usize) % 8 != 0 {
                        expected[last] |= 0x80;
                        assert!(read(&mut WireCursor::new(&expected), rows, 1).is_err());
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA device zero"]
    fn device_packed_diagonals_match_all_canonical_modes_and_strided_rows() {
        use crate::cuda::{CpuReferenceGpuBackend, CudaKernelBackend, GpuKernelBackend};
        let gpu = CudaKernelBackend::open(0).unwrap();
        let (rows, k, planes) = (768usize, 16usize, 5usize);
        let plane = 1024 * k;
        let digits = [1, 4, 12];
        let mut lanes = vec![128; (digits.iter().sum::<usize>() + 1) * k];
        lanes[0] = 129;
        for (i, x) in lanes[k..17 * k].iter_mut().enumerate() {
            *x = (i * 73 + 19) as u8;
        }
        lanes[17 * k..].fill(1);
        let mut weights = vec![0i8; (planes - 1) * plane + rows * k];
        for i in 0..rows {
            let r = i % 256;
            let z = match r % 8 {
                0..=3 => 0,
                4..=5 => 16,
                6 => 32,
                _ => 48,
            } + r % 16;
            // Group two ties Raw/PFOR/Rice, PFOR low 0/1, PFOR/Rice,
            // Rice k0/k1 and Raw/PFOR respectively. Group three tests
            // escapes of width zero and one and the bitmap crossover.
            let fixed =
                |m: u32, n: usize, h: usize| unzigzag(if r < n { m } else { (r % h) as u32 }) as i8;
            let first = match i / 256 {
                0 => [
                    0,
                    unzigzag(128 + (r % 128) as u32) as i8,
                    if r == 17 { -1 } else { 0 },
                    if r < 40 { 127 } else { 0 },
                    unzigzag(z as u32) as i8,
                ],
                1 => [
                    fixed(1, 92, 8),
                    fixed(5, 126, 1),
                    fixed(1, 74, 13),
                    fixed(6, 34, 3),
                    fixed(1, 30, 1),
                ],
                _ => [
                    fixed(8, 1, 3),
                    fixed(9, 1, 3),
                    fixed(254, 30, 1),
                    fixed(254, 31, 1),
                    0,
                ],
            };
            for (p, value) in first.into_iter().enumerate() {
                let at = p * plane + i * k;
                weights[at] = value;
                for j in 1..k {
                    weights[at + j] = (i * 17 + j * 117 + p * 193) as i8;
                }
            }
        }
        let mut sums = CpuReferenceGpuBackend
            .int8_diagonals(&weights, plane, planes, rows, &lanes, k, &digits)
            .unwrap();
        let mut positions = vec![vec![73]; digits.len()];
        assert!(gpu
            .try_pack_obpc(
                &weights,
                plane,
                planes,
                rows,
                &lanes,
                k,
                &digits,
                &mut positions
            )
            .unwrap());
        for (&g, got) in digits.iter().zip(&positions) {
            let pitch = g + planes - 1;
            let tail = sums.split_off(rows * pitch);
            let mut reference = vec![73];
            assert!(write(&mut reference, &sums, pitch, usize::MAX));
            assert_eq!(got, &reference);
            sums = tail;
        }
        assert!(sums.is_empty());
        let mut cur = WireCursor::new(&positions[0][1..]);
        for mode in 0..5 {
            let tag = usize::from(cur.remaining_bytes()[0]);
            assert_eq!(tag.div_ceil(32), mode);
            read(&mut cur, 256, 1).unwrap();
        }
        for tag in [3, 65, 66, 97, 1, 97, 97, 33, 65, 0] {
            assert_eq!(cur.remaining_bytes()[0], tag);
            read(&mut cur, 256, 1).unwrap();
        }
        assert_eq!(cur.remaining(), 0);
        let old = positions.clone();
        let short = &weights[..weights.len() - k];
        assert!(!gpu
            .try_pack_obpc(
                short,
                plane,
                planes,
                rows - 1,
                &lanes,
                k,
                &digits,
                &mut positions
            )
            .unwrap());
        assert_eq!(positions, old);
        assert!(gpu
            .try_pack_obpc(
                short,
                plane,
                planes,
                rows,
                &lanes,
                k,
                &digits,
                &mut positions
            )
            .is_err());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA device zero"]
    fn device_packed_diagonals_retry_the_whole_chunk_if_the_last_group_expands() {
        use crate::cuda::{CudaKernelBackend, GpuKernelBackend};
        let gpu = CudaKernelBackend::open(0).unwrap();
        // Direct i32 is safe at K=65,536. The first 256 rows pack to
        // one byte. Every last-group sum is +2^30, forcing Raw32.
        let (rows, k) = (512, 65_536);
        let mut weights = vec![0i8; rows * k];
        weights[256 * k..].fill(-128);
        let mut lanes = vec![0u8; 2 * k];
        lanes[k..].fill(1);
        let mut positions = [vec![17, 42]];
        assert!(!gpu
            .try_pack_obpc(&weights, rows * k, 1, rows, &lanes, k, &[1], &mut positions)
            .unwrap());
        assert_eq!(positions, [vec![17, 42]]);
        let sums = gpu
            .int8_diagonals(&weights, rows * k, 1, rows, &lanes, k, &[1])
            .unwrap();
        assert_eq!(&sums[..256], &[0; 256]);
        assert_eq!(&sums[256..], &[1 << 30; 256]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA device zero"]
    fn device_packed_diagonals_scan_a_partial_second_tile_and_bound_the_total() {
        use crate::cuda::{CudaKernelBackend, GpuKernelBackend};
        let gpu = CudaKernelBackend::open(0).unwrap();
        let (rows, k) = (257usize * 256, 16);
        let plane = rows.next_power_of_two() * k;
        let mut lanes = vec![0; 2 * k];
        lanes[k..].fill(1);
        let mut weights = vec![-128; rows * k];
        let mut positions = [vec![73]];
        // +2^18 in every row gives Raw20. Its 641 bytes fit the group
        // but exceed the staging budget for a single group by one.
        assert!(!gpu
            .try_pack_obpc(
                &weights[..256 * k],
                plane,
                1,
                256,
                &lanes,
                k,
                &[1],
                &mut positions
            )
            .unwrap());
        assert_eq!(positions, [vec![73]]);

        // A zero first group makes room for 256 full Raw20 groups.
        // Vary the first row of each group to make reordering visible.
        weights[..256 * k].fill(0);
        let mut sums = vec![1 << 18; rows];
        sums[..256].fill(0);
        for group in 1..=256 {
            let row = group * 256;
            let value = group as i8;
            weights[row * k] = value;
            sums[row] -= 128 * (i32::from(value) + 128);
        }
        let mut expected = vec![73];
        assert!(write(&mut expected, &sums, 1, usize::MAX));
        assert_eq!(expected.len(), 2 + 256 * 641);
        assert!(gpu
            .try_pack_obpc(&weights, plane, 1, rows, &lanes, k, &[1], &mut positions)
            .unwrap());
        assert_eq!(positions, [expected]);
    }

    #[test]
    fn all_five_modes_selected_and_roundtripped_across_ragged_heights() {
        // 1. All-zero
        let enc = roundtrip_and_check_bijection(&vec![0i32; 256], 256, 1);
        assert_eq!(enc, [0]);

        // 2. Raw (uniform 16-bit full range)
        let raw_vals: Vec<i32> = (0..256u32)
            .map(|r| unzigzag(0x8000 | (r.wrapping_mul(257) & 0x7fff)))
            .collect();
        let enc = roundtrip_and_check_bijection(&raw_vals, 256, 1);
        assert_eq!(enc[0], 16);

        // 3. PFOR-Index (2 outliers in 256 rows -> low=0, exc_count=2 <= 30)
        let mut idx_vals = vec![0i32; 256];
        idx_vals[17] = 100_000;
        idx_vals[200] = -50_000;
        let enc = roundtrip_and_check_bijection(&idx_vals, 256, 1);
        assert!((TAG_PFOR_IDX_BASE..TAG_PFOR_BMP_BASE).contains(&enc[0]));

        // Also test 1-bit sparse column (max_bits == 1, low == 0, high_bits == 0).
        let mut one_bit_sparse = vec![0i32; 256];
        one_bit_sparse[42] = -1; // zigzag = 1
        let enc = roundtrip_and_check_bijection(&one_bit_sparse, 256, 1);
        assert_eq!(enc, [TAG_PFOR_IDX_BASE, 1, 0, 42]);

        // 4. PFOR-Bitmap (40 large outliers out of 256 -> exc_count + 1 = 41 >= 32)
        let mut bmp_vals = vec![0i32; 256];
        for r in 0..40 {
            bmp_vals[r * 6] = 1_000_000 + r as i32;
        }
        let enc = roundtrip_and_check_bijection(&bmp_vals, 256, 1);
        assert!((TAG_PFOR_BMP_BASE..TAG_RICE_BASE).contains(&enc[0]));

        // 5. Escaped-Rice without escapes (smooth small Laplace-like values, q < 8)
        let mut rice_vals = Vec::with_capacity(256);
        for r in 0..256 {
            let z = match r % 8 {
                0..=3 => (r % 16) as u32,
                4..=5 => 16 + (r % 16) as u32,
                6 => 32 + (r % 16) as u32,
                _ => 48 + (r % 16) as u32,
            };
            rice_vals.push(unzigzag(z));
        }
        let enc = roundtrip_and_check_bijection(&rice_vals, 256, 1);
        assert!(enc[0] >= TAG_RICE_BASE && enc[0] <= TAG_RICE_BASE + 31);

        // 6. Escaped-Rice with escapes (smooth body + tail q >= 8)
        let mut rice_esc = rice_vals.clone();
        rice_esc[5] = unzigzag(500);
        rice_esc[200] = unzigzag(1200);
        let enc = roundtrip_and_check_bijection(&rice_esc, 256, 1);
        assert!(enc[0] >= TAG_RICE_BASE && enc[0] <= TAG_RICE_BASE + 31);

        // 7. Escaped-Rice with escapes where every escaped value has q == 8 (esc_bits == 0)
        let mut rice_esc0 = rice_vals.clone();
        let k = u32::from(enc[0] - TAG_RICE_BASE);
        rice_esc0[10] = unzigzag(RICE_Q_ESC << k);
        let enc0 = roundtrip_and_check_bijection(&rice_esc0, 256, 1);
        assert_eq!(enc0[0], TAG_RICE_BASE + k as u8);

        // 8. Ragged block heights and multi-block + multi-column matrices
        for rows in [
            1usize, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 64, 127, 128, 255, 256, 257, 513,
        ] {
            let mut matrix = Vec::with_capacity(rows * 5);
            for r in 0..rows {
                matrix.push(0); // col 0: zero
                matrix.push(if r == rows / 2 { 50_000 } else { 0 }); // col 1: sparse
                matrix.push(if r % 3 == 0 {
                    (r as i32) * 1000
                } else {
                    (r as i32) & 3
                }); // col 2: bimodal
                matrix.push(unzigzag((r as u32 * 37) % 100)); // col 3: smooth
                matrix.push(if r % 2 == 0 { i32::MIN } else { i32::MAX }); // col 4: extreme
            }
            roundtrip_and_check_bijection(&matrix, rows, 5);
        }
    }

    #[test]
    fn deterministic_tie_breaking_and_noncanonical_mode_rejection() {
        // 1. Exact four-way 6-byte tie (Raw == PFOR-Bitmap(low=2) == Rice(k0=2) == Rice(k1=3)):
        //    n = 8, z = [16, 15, 15, 3, 3, 3, 3, 3] (max_bits = 5):
        //    - Raw(bits=5): 1 + ceil(40/8) = 6 B
        //    - PFOR-Bitmap(low=2, exc=3, h=[3,2,2], high_bits=2): 2 + 2 + 1 + 1 = 6 B
        //    - Rice(k0=2): q=[4,3,3,0,0,0,0,0], unary=18b=3B -> 1 + 2 + 3 = 6 B
        //    - Rice(k1=3): q=[2,1,1,0,0,0,0,0], unary=12b=2B -> 1 + 3 + 2 = 6 B
        //    Raw MUST win, and valid-structure encodings under every tied mode MUST fail!
        let tie_z = [16u32, 15, 15, 3, 3, 3, 3, 3];
        let tie_sums: Vec<i32> = tie_z.iter().map(|&v| unzigzag(v)).collect();
        let enc = roundtrip_and_check_bijection(&tie_sums, 8, 1);
        assert_eq!(enc.len(), 6);
        assert_eq!(enc[0], 5, "Raw must beat PFOR and Rice on exact 6-byte tie");
        // Valid-structure PFOR-Bitmap(low=2, high_bits=2) for tie_z:
        // low2 = [0,3,3,3,3,3,3,3] -> 0xfc, 0xff; bmp = 0x07; highs = [3,2,2] (2b each) -> 0x2b.
        let noncanon_pfor = [TAG_PFOR_BMP_BASE + 2, 2, 0xfc, 0xff, 0x07, 0x2b];
        assert_eq!(noncanon_pfor.len(), 6);
        assert!(read(&mut WireCursor::new(&noncanon_pfor), 8, 1).is_err());
        // Valid-structure Rice(k=2) for tie_z:
        // low2 = 0xfc, 0xff; unary q=[4(00001),3(0001),3(0001),0(1),0(1),0(1),0(1),0(1)]
        // bits (LSB-first): 00001_0001_0001_11111 = 0b11_11110001_00010000 -> [0x10, 0xf1, 0x03].
        let noncanon_rice0 = [TAG_RICE_BASE + 2, 0xfc, 0xff, 0x10, 0xf1, 0x03];
        assert_eq!(noncanon_rice0.len(), 6);
        assert!(read(&mut WireCursor::new(&noncanon_rice0), 8, 1).is_err());
        // Valid-structure Rice(k=3) for tie_z:
        // low3 = [0,7,7,3,3,3,3,3] -> 24 bits: 0 | (7<<3) | (7<<6) | (3<<9) | (3<<12) | (3<<15) | (3<<18) | (3<<21)
        let low3: u32 =
            (7 << 3) | (7 << 6) | (3 << 9) | (3 << 12) | (3 << 15) | (3 << 18) | (3 << 21);
        let low3_b = low3.to_le_bytes();
        // unary q=[2(001),1(01),1(01),0(1),0(1),0(1),0(1),0(1)] = 0b1111_1101_0100 (12b) -> [0xd4, 0x0f]? Wait:
        // bit0..2=001 (0x4), bit3..4=01 (0x10), bit5..6=01 (0x40), bit7..11=11111 (0x0f80) -> 0x0fd4 -> [0xd4, 0x0f] -> check:
        // bits: 0:0, 1:0, 2:1, 3:0, 4:1, 5:0, 6:1, 7:1 -> 0b1101_0100 = 0xd4; bits 8..11: 1111 -> 0x0f.
        let noncanon_rice1 = [
            TAG_RICE_BASE + 3,
            low3_b[0],
            low3_b[1],
            low3_b[2],
            0xd4,
            0x0f,
        ];
        assert_eq!(noncanon_rice1.len(), 6);
        assert!(read(&mut WireCursor::new(&noncanon_rice1), 8, 1).is_err());

        // 2. PFOR-Index vs PFOR-Bitmap disjoint boundary at n = 256 (bitmap_bytes = 32):
        //    exc_count = 30 -> 30 + 2 == 32 -> Index (3 + 30 + high);
        //    exc_count = 31 -> 31 + 1 == 32 -> Bitmap (2 + 32 + high).
        let mut bound_30 = vec![0i32; 256];
        bound_30[..30].fill(1_000_000);
        let enc30 = roundtrip_and_check_bijection(&bound_30, 256, 1);
        assert_eq!(enc30[0], TAG_PFOR_IDX_BASE);
        let mut bound_31 = bound_30.clone();
        bound_31[30] = 1_000_000;
        let enc31 = roundtrip_and_check_bijection(&bound_31, 256, 1);
        assert_eq!(enc31[0], TAG_PFOR_BMP_BASE);

        // 3. Valid-structure Raw encoding of a sparse PFOR block MUST be rejected.
        let mut sparse = vec![0i32; 256];
        sparse[0] = unzigzag(1);
        let canon = roundtrip_and_check_bijection(&sparse, 256, 1);
        assert_eq!(canon[0], TAG_PFOR_IDX_BASE);
        let mut raw_sparse = vec![0u8; 33];
        raw_sparse[0] = 1; // Raw 1-bit
        raw_sparse[1] = 1; // row 0 = 1
        assert!(read(&mut WireCursor::new(&raw_sparse), 256, 1).is_err());

        // 4. Deterministic tie between two PFOR `low` values: smaller `low` MUST win.
        //    n = 256, 1 value z = 255 (8 bits), 255 values z = 0:
        //    low = 0: exc = 1, high = 254 (8 bits) -> 3 + 0 + 1 + 1 = 5 B (strictly smallest).
        //    Construct 24 values z = 1 (1 bit), 1 value z = 1024 (11 bits), 231 values z = 0:
        //    low = 0: exc = 25, high = 1023 (10 bits) -> 3 + 0 + 25 + ceil(250/8)=32 = 60 B
        //    low = 1: exc = 1, high = 511 (9 bits) -> 3 + 32 + 1 + 2 = 38 B
        //    Check tie case: n = 16 (bitmap_bytes = 2), 14 zeros, 1 val = 1, 1 val = 16 (5 bits):
        //    low = 0: exc = 2 (Bitmap: 2+1>=2), high = 15 (4 bits) -> 2 + 0 + 2 + 1 = 5 B
        //    low = 1: exc = 1 (Bitmap: 1+1>=2), high = 7 (3 bits) -> 2 + 2 + 2 + 1 = 7 B
        //    Find an exact low0 vs low1 PFOR tie by brute check on n = 8:
        let mut tie_low_found = false;
        for a in 1..=3u32 {
            for b in 4..=63u32 {
                let mut z = [0u32; 8];
                z[0] = b;
                z[1] = a;
                let max_bits = bit_width(b);
                let raw_b = 1 + (8 * max_bits as usize).div_ceil(8);
                let mut per_low = Vec::new();
                for low in 0..max_bits {
                    let exc = z.iter().filter(|&&v| (v >> low) != 0).count();
                    if exc == 0 || exc >= 8 {
                        continue;
                    }
                    let hb = bit_width((b >> low) - 1) as usize;
                    let bytes = 2 + low as usize + 1 + (exc * hb).div_ceil(8);
                    per_low.push((low, hb, bytes));
                }
                if let Some(&(_, _, min_b)) = per_low.iter().min_by_key(|x| x.2) {
                    let tied: Vec<_> = per_low.iter().filter(|x| x.2 == min_b).collect();
                    if min_b < raw_b && tied.len() >= 2 {
                        let sums: Vec<i32> = z.iter().map(|&v| unzigzag(v)).collect();
                        let canon = roundtrip_and_check_bijection(&sums, 8, 1);
                        if canon[0] == TAG_PFOR_BMP_BASE + tied[0].0 as u8 {
                            // Encode with the tied larger low `tied[1]` and verify rejection!
                            let (low2, hb2, _) = *tied[1];
                            let mut forged = [0u8; 64];
                            forged[0] = TAG_PFOR_BMP_BASE + low2 as u8;
                            forged[1] = hb2 as u8;
                            let mut at = pack_low_bits_into(&mut forged, 2, &z, low2);
                            let mut bmp = 0u8;
                            let mut hs = Vec::new();
                            for (i, &v) in z.iter().enumerate() {
                                if (v >> low2) != 0 {
                                    bmp |= 1 << i;
                                    hs.push((v >> low2) - 1);
                                }
                            }
                            forged[at] = bmp;
                            at += 1;
                            let end = pack_low_bits_into(&mut forged, at, &hs, hb2 as u32);
                            assert_eq!(end, canon.len());
                            assert!(read(&mut WireCursor::new(&forged[..end]), 8, 1).is_err());
                            tie_low_found = true;
                            break;
                        }
                    }
                }
            }
            if tie_low_found {
                break;
            }
        }
        assert!(tie_low_found, "expected a PFOR low tie test vector");

        // 5. Randomized multi-distribution stress check (500 blocks, all ragged lengths).
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..500usize {
            let rows = match case % 7 {
                0 => 256,
                1 => 128,
                2 => 64,
                3 => 32,
                4 => 17,
                5 => (next() as usize % 255) + 1,
                _ => 256 + (next() as usize % 37),
            };
            let width = (case % 3) + 1;
            let mut sums = Vec::with_capacity(rows * width);
            for _ in 0..rows {
                for c in 0..width {
                    let r = next();
                    let val = match (case + c) % 6 {
                        0 => 0,
                        1 => {
                            if (r & 31) == 0 {
                                (r >> 32) as i32
                            } else {
                                0
                            }
                        }
                        2 => {
                            if (r & 7) == 0 {
                                ((r >> 16) & 0x3ffff) as i32 - 0x20000
                            } else {
                                ((r & 15) as i32) - 8
                            }
                        }
                        3 => {
                            let g = ((r & 0x7f) as i32)
                                + (((r >> 8) & 0x7f) as i32)
                                + (((r >> 16) & 0x7f) as i32)
                                - 192;
                            g * 4
                        }
                        4 => (r as i32) >> 10,
                        _ => (r as i32) & 0x7fff_ffff,
                    };
                    sums.push(val);
                }
            }
            roundtrip_and_check_bijection(&sums, rows, width);
        }
    }

    #[test]
    fn exact_all_widths_extreme_and_malformed_blocks_rejected() {
        let mut sums = Vec::new();
        for r in 0..261 {
            for bits in 0..=32 {
                let unsigned = match (bits, r % 3) {
                    (0, _) | (_, 0) => 0u32,
                    (n, 1) => 1 << (n - 1),
                    (n, _) => u32::MAX >> (32 - n),
                };
                sums.push(unzigzag(unsigned));
            }
        }
        roundtrip_and_check_bijection(&sums, 261, 33);
        assert!(!write(&mut vec![], &sums, 33, 1));

        let mut extreme = vec![];
        assert!(write(&mut extreme, &[i32::MIN, i32::MAX], 1, usize::MAX));
        assert_eq!(extreme, [32, 255, 255, 255, 255, 254, 255, 255, 255]);

        // Reserved tags 129..=255 rejected.
        for tag in [129u8, 130, 200, 255] {
            assert!(read(&mut WireCursor::new(&[tag]), 1, 1).is_err());
        }

        // Non-minimal Raw width and bad pad bits rejected.
        for malformed in [&[1u8][..], &[1, 0x80], &[2, 1], &[1, 0]] {
            assert!(read(&mut WireCursor::new(malformed), 1, 1).is_err());
        }

        // PFOR-Index: reject exc_count == 0, exc_count + 2 > bitmap_bytes, out-of-order/dup/OOB indices, u32 overflow, non-minimal high_bits.
        // For n=256 (bitmap_bytes=32):
        assert!(read(&mut WireCursor::new(&[TAG_PFOR_IDX_BASE, 0, 0]), 256, 1).is_err());
        // exc_count = 31 -> 31 + 2 = 33 > 32 (must use Bitmap instead!)
        let mut too_many_idx = vec![TAG_PFOR_IDX_BASE, 31, 0];
        too_many_idx.extend(0..31u8);
        assert!(read(&mut WireCursor::new(&too_many_idx), 256, 1).is_err());
        // Duplicate index [5, 5]
        assert!(read(
            &mut WireCursor::new(&[TAG_PFOR_IDX_BASE, 2, 0, 5, 5]),
            256,
            1
        )
        .is_err());
        // Descending index [6, 5]
        assert!(read(
            &mut WireCursor::new(&[TAG_PFOR_IDX_BASE, 2, 0, 6, 5]),
            256,
            1
        )
        .is_err());
        // OOB index 19 for n=19 (bitmap_bytes=3, exc_count=1 -> 1+2<=3 legal count, OOB idx)
        assert!(read(&mut WireCursor::new(&[TAG_PFOR_IDX_BASE, 1, 0, 19]), 19, 1).is_err());
        // PFOR-Index impossible for n <= 16 (bitmap_bytes <= 2)
        assert!(read(&mut WireCursor::new(&[TAG_PFOR_IDX_BASE, 1, 0, 0]), 16, 1).is_err());
        // PFOR-Index u32 overflow: low=31, exc_count=1, high_bits=1, low_payload=32*31=992 B, idx=0, h=1 -> (1+1)<<31 overflows u32!
        let mut idx_overflow = vec![TAG_PFOR_IDX_BASE + 31, 1, 1];
        idx_overflow.extend(vec![0u8; (256 * 31usize).div_ceil(8)]);
        idx_overflow.push(0); // idx 0
        idx_overflow.push(1); // h = 1 -> shifted = 2 << 31 = 2^32
        assert!(read(&mut WireCursor::new(&idx_overflow), 256, 1).is_err());

        // PFOR-Bitmap: reject exc_count == 0, exc_count == n, exc_count + 1 < bitmap_bytes, nonzero unused bitmap bits, u32 overflow.
        let mut bmp_zero = vec![TAG_PFOR_BMP_BASE, 0];
        bmp_zero.extend([0u8; 32]);
        assert!(read(&mut WireCursor::new(&bmp_zero), 256, 1).is_err());
        // For n=256, exc_count=1 -> 1 + 1 = 2 < 32 (must use Index instead!)
        let mut bmp_too_few = vec![TAG_PFOR_BMP_BASE, 0];
        let mut bm = [0u8; 32];
        bm[0] = 1;
        bmp_too_few.extend(bm);
        assert!(read(&mut WireCursor::new(&bmp_too_few), 256, 1).is_err());
        // For n=9 (bitmap_bytes=2), unused bit 1 of byte 1 (bit 9) set -> rejected!
        let bmp_bad_pad = [TAG_PFOR_BMP_BASE, 0, 0x01, 0x02];
        assert!(read(&mut WireCursor::new(&bmp_bad_pad), 9, 1).is_err());
        // For n=8, exc_count == 8 == n -> rejected!
        let bmp_all_exc = [TAG_PFOR_BMP_BASE, 0, 0xff];
        assert!(read(&mut WireCursor::new(&bmp_all_exc), 8, 1).is_err());

        // Escaped-Rice: reject nonzero unary pad bits, quotient u32 overflow (k=31, q=2), escape u32 overflow (k=29, q=8), non-minimal esc_bits.
        // k=31, n=1: low_payload = 4 bytes (31 bits -> top bit 0), unary = 0b0000_0100 (q=2 -> 2<<31 overflows u32!)
        let rice_q_overflow = [TAG_RICE_BASE + 31, 0, 0, 0, 0, 0b0000_0100];
        assert!(read(&mut WireCursor::new(&rice_q_overflow), 1, 1).is_err());
        // k=29, n=1: low_payload = 4 bytes, unary = 0x00 (escaped -> q>=8, 8<<29 = 2^32 overflows u32!), esc_bits=0
        let rice_esc_overflow = [TAG_RICE_BASE + 29, 0, 0, 0, 0, 0x00, 0];
        assert!(read(&mut WireCursor::new(&rice_esc_overflow), 1, 1).is_err());
        // k=0, n=2: unary = 0b1000_0011 (two q=0 codes in bits 0..2, plus stray nonzero pad bit 7!)
        let rice_bad_unary_pad = [TAG_RICE_BASE, 0b1000_0011];
        assert!(read(&mut WireCursor::new(&rice_bad_unary_pad), 2, 1).is_err());
    }
}
