//! Lossless canonical `OBRY` v2 codec for public served BF16 projection outputs (`Y[p, o]`).
//!
//! Each `OBRY` v2 frame encodes `P * R` finite BF16 words in contiguous blocks of up to
//! `BLOCK_WORDS = 256` words, exploiting the narrow exponent concentration of transformer
//! activations/outputs (`H(exp) ~ 2.5–3.8` bits vs 8 bits raw) while keeping `(sign, mantissa)`
//! intact (`sm = ((w >> 8) & 0x80) | (w & 0x7f)`) and preserving `-0.0` (`0x8000`) vs `+0.0`
//! (`0x0000`) bit-for-bit. All 256 non-finite BF16 bit patterns (`exp == 0xff`) are rejected
//! fail-closed on both encode and decode.
//!
//! Block tag table (`0..=16`; `17..=255` reserved and rejected fail-closed):
//! - `tag == 0`: All `+0.0` (`0x0000`, `1` B).
//! - `tag in 1..=8`: Dense inner mode `inner = tag - 1`:
//!   - `0`: Raw LE16 finite words (`1 + 2n` B).
//!   - `1`: Constant exponent (`[tag][exp: u8][sm: n B]`).
//!   - `2..=4`: Sliding-window delta-escape (`low = 2, 3, 4`; `span = 3, 7, 15`):
//!     `[tag][e_min: u8][sm: n B][codes: ceil(n*low/8) B][esc_exps: n_esc B]`.
//!   - `5..=7`: Split-stream Escaped Rice (`k = 0, 1, 2`; `Q_ESC = 8`) around mode exponent:
//!     `[tag][base: u8][sm: n B][low_bits: ceil(n*k/8) B][unary: ceil(ub/8) B][esc_exps: n_esc B]`.
//!     Escaped rows pin `low_bits = 0` canonically and emit raw exponent `e < 255` in `esc_exps`.
//! - `tag in 9..=16`: `SparsePlusZero` + inner mode `inner = tag - 9`:
//!   `[tag][nz_bitmap: ceil(n/8) B][inner payload without tag for nz != 0x0000 words]`.
//!
//! Tie-breaking is deterministic and total: smallest `tag` wins exact byte ties; smallest
//! `e_min` wins window ties; smallest `base` wins mode-exponent ties. Both encoder and decoder
//! bound the uncompressed extent (`raw_total <= cap`, anti-decompression-bomb invariant). The
//! decoder enforces every structural invariant, `select_block_mode(decoded).0 == parsed_mode`,
//! `v2.len() < raw_total`, and rejects `OBRY` v1 fallback whenever canonical `OBRY` v2 is
//! strictly shorter — guaranteeing a strict global bijection `encode(decode(bytes)) == bytes`.

use super::wire::{check_size, invalid, open_frame, HEADER_BYTES};
use crate::OboroError;
use oboro_core::{Sha512, WireCursor};

/// Magic prefix shared by raw `OBRY` v1 and compact `OBRY` v2 served-output frames.
pub const OBRY_MAGIC: [u8; 4] = *b"OBRY";
/// Canonical packed `OBRY` version.
pub const OBRY_PACKED_VERSION: u8 = 2;
/// Words per canonical `OBRY` v2 block.
pub const BLOCK_WORDS: usize = 256;

const RICE_Q_ESC: u16 = 8;
const TAG_ZERO: u8 = 0;
const TAG_DENSE_BASE: u8 = 1;
const TAG_SPARSE_BASE: u8 = 9;
const MAX_TAG: u8 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InnerMode {
    Raw,
    ConstExp { exp: u8 },
    Window { low: u8, e_min: u8 },
    Rice { k: u8, base: u8 },
}

impl InnerMode {
    #[inline]
    const fn index(self) -> u8 {
        match self {
            Self::Raw => 0,
            Self::ConstExp { .. } => 1,
            Self::Window { low: 2, .. } => 2,
            Self::Window { low: 3, .. } => 3,
            Self::Window { low: 4, .. } => 4,
            Self::Window { .. } => unreachable!(),
            Self::Rice { k, .. } => 5 + k,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockMode {
    AllPlusZero,
    Dense(InnerMode),
    SparsePlusZero(InnerMode),
}

impl BlockMode {
    #[inline]
    const fn tag(self) -> u8 {
        match self {
            Self::AllPlusZero => TAG_ZERO,
            Self::Dense(inner) => TAG_DENSE_BASE + inner.index(),
            Self::SparsePlusZero(inner) => TAG_SPARSE_BASE + inner.index(),
        }
    }
}

#[inline(always)]
const fn is_nonfinite_bf16(w: u16) -> bool {
    (w & 0x7f80) == 0x7f80
}

#[inline(always)]
const fn split_bf16(w: u16) -> (u8, u8) {
    let sm = (((w >> 8) & 0x80) | (w & 0x7f)) as u8;
    let exp = ((w >> 7) & 0xff) as u8;
    (sm, exp)
}

#[inline(always)]
const fn join_bf16(sm: u8, exp: u8) -> u16 {
    (((sm & 0x80) as u16) << 8) | ((exp as u16) << 7) | ((sm & 0x7f) as u16)
}

#[inline(always)]
const fn zigzag_i16(d: i16) -> u16 {
    ((d as u16) << 1) ^ ((d >> 15) as u16)
}

#[inline(always)]
const fn unzigzag_i16(z: u16) -> i16 {
    ((z >> 1) as i16) ^ -((z & 1) as i16)
}

/// Reusable 256-bit-bitmap exponent histogram (`0..=255`; bit `255` detects non-finite BF16).
///
/// Updates are completely branchless (`hist[e] += 1; occ_mask[e >> 6] |= 1 << (e & 63)`),
/// `extract_sorted_occ` yields the occupied exponents in strictly ascending order via
/// `trailing_zeros` with zero sorting, and `clear` resets only the occupied bins.
struct HistTracker {
    hist: [u16; 256],
    occ_mask: [u64; 4],
    occ: [u8; 256],
    occ_len: usize,
}

impl HistTracker {
    fn new() -> Self {
        Self {
            hist: [0u16; 256],
            occ_mask: [0u64; 4],
            occ: [0u8; 256],
            occ_len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.occ_len > 0 {
            for &e in &self.occ[..self.occ_len] {
                self.hist[usize::from(e)] = 0;
            }
            self.occ_len = 0;
        } else {
            // If `extract_sorted_occ` wasn't called (e.g. early error or AllPlusZero), clear via mask.
            for (chunk, &bits) in self.occ_mask.iter().enumerate() {
                let mut m = bits;
                let base = chunk << 6;
                while m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    self.hist[base + tz] = 0;
                    m &= m - 1;
                }
            }
        }
        self.occ_mask = [0u64; 4];
    }

    #[inline(always)]
    fn add(&mut self, exp: u8) {
        let e = usize::from(exp);
        self.hist[e] += 1;
        self.occ_mask[e >> 6] |= 1u64 << (e & 63);
    }

    #[inline]
    fn add_count(&mut self, exp: u8, count: u16) {
        if count == 0 {
            return;
        }
        let e = usize::from(exp);
        self.hist[e] += count;
        self.occ_mask[e >> 6] |= 1u64 << (e & 63);
    }

    #[inline]
    fn has_nonfinite(&self) -> bool {
        (self.occ_mask[3] >> 63) != 0
    }

    #[inline]
    fn extract_sorted_occ(&mut self) -> usize {
        let mut len = 0usize;
        for (chunk, &bits) in self.occ_mask.iter().enumerate() {
            let mut m = bits;
            let base = (chunk << 6) as u8;
            while m != 0 {
                let tz = m.trailing_zeros() as u8;
                self.occ[len] = base + tz;
                len += 1;
                m &= m - 1;
            }
        }
        self.occ_len = len;
        len
    }
}

/// Exact `O(k)` two-pointer sliding-window optimum over `e_min in 0..=(255 - span)` using the
/// sorted occupied exponent list `occ`.
///
/// Proof of optimality: let `e*` be the smallest maximizer in `0..=(255 - span)`. If `e* > 0`,
/// then `hist[e* + span - 1] > 0` (otherwise shifting left to `e* - 1` yields at least the same
/// count with a smaller `e_min`). Hence every smallest maximizer has `e* == 0` or
/// `e* == occ[r] - (span - 1)` for some occupied exponent `occ[r]`. Visiting `occ` in ascending
/// order checks every candidate in non-decreasing `e_min` order, breaking exact ties to the
/// smallest `e_min`.
#[inline]
fn best_window_sparse(hist: &[u16; 256], occ: &[u8], span: usize) -> (u8, usize) {
    let mut l = 0usize;
    let mut win = 0usize;
    let mut best_cnt = 0usize;
    let mut best_e = 0u8;
    for &er_u8 in occ {
        let er = usize::from(er_u8);
        win += usize::from(hist[er]);
        let e_min = er.saturating_sub(span - 1);
        while usize::from(occ[l]) < e_min {
            win -= usize::from(hist[usize::from(occ[l])]);
            l += 1;
        }
        if win > best_cnt {
            best_cnt = win;
            best_e = e_min as u8;
        }
    }
    (best_e, best_cnt)
}

/// Deterministic mode exponent over sorted `occ`. Ties break toward the smallest exponent.
#[inline]
fn mode_exp_sparse(hist: &[u16; 256], occ: &[u8]) -> u8 {
    let mut best_cnt = 0u16;
    let mut best_e = occ[0];
    for &e in occ {
        let c = hist[usize::from(e)];
        if c > best_cnt {
            best_cnt = c;
            best_e = e;
        }
    }
    best_e
}

/// Select the canonical inner mode (excluding the 1-byte block tag) for `m >= 1` finite words.
/// Returns `(mode, total_block_bytes_including_prefix)`.
fn select_inner_mode(
    m: usize,
    hist: &[u16; 256],
    occ: &[u8],
    prefix_bytes: usize,
) -> (InnerMode, usize) {
    // inner = 0: Raw LE16 words.
    let mut best = InnerMode::Raw;
    let mut best_bytes = prefix_bytes + 2 * m;

    // inner = 1: Constant exponent.
    if occ.len() == 1 {
        let bytes = prefix_bytes + 1 + m;
        if bytes < best_bytes {
            best_bytes = bytes;
            best = InnerMode::ConstExp { exp: occ[0] };
        }
    }

    // inner = 2, 3, 4: Sliding-window delta-escape (low = 2, 3, 4; span = 3, 7, 15).
    for (low, span) in [(2u8, 3usize), (3u8, 7usize), (4u8, 15usize)] {
        let (e_min, covered) = best_window_sparse(hist, occ, span);
        let n_esc = m - covered;
        let bytes = prefix_bytes + 1 + m + (m * usize::from(low)).div_ceil(8) + n_esc;
        if bytes < best_bytes {
            best_bytes = bytes;
            best = InnerMode::Window { low, e_min };
        }
    }

    // inner = 5, 6, 7: Split-stream Escaped Rice (k = 0, 1, 2; Q_ESC = 8) around mode exponent.
    let base = mode_exp_sparse(hist, occ);
    let base_i16 = i16::from(base);
    let (mut ub0, mut esc0) = (0usize, 0usize);
    let (mut ub1, mut esc1) = (0usize, 0usize);
    let (mut ub2, mut esc2) = (0usize, 0usize);
    for &e_u8 in occ {
        let cnt = usize::from(hist[usize::from(e_u8)]);
        let z = zigzag_i16(i16::from(e_u8) - base_i16);
        let q0 = z;
        ub0 += cnt * usize::from(q0.min(RICE_Q_ESC - 1) + 1);
        esc0 += cnt * usize::from(q0 >= RICE_Q_ESC);
        let q1 = z >> 1;
        ub1 += cnt * usize::from(q1.min(RICE_Q_ESC - 1) + 1);
        esc1 += cnt * usize::from(q1 >= RICE_Q_ESC);
        let q2 = z >> 2;
        ub2 += cnt * usize::from(q2.min(RICE_Q_ESC - 1) + 1);
        esc2 += cnt * usize::from(q2 >= RICE_Q_ESC);
    }
    for (k, ub, n_esc) in [(0u8, ub0, esc0), (1u8, ub1, esc1), (2u8, ub2, esc2)] {
        let bytes =
            prefix_bytes + 1 + m + (m * usize::from(k)).div_ceil(8) + ub.div_ceil(8) + n_esc;
        if bytes < best_bytes {
            best_bytes = bytes;
            best = InnerMode::Rice { k, base };
        }
    }

    (best, best_bytes)
}

/// Select the canonical block mode from an already-populated `HistTracker` (`1 <= n <= 256`).
fn select_block_mode_from_hist(
    n: usize,
    plus_zero_count: usize,
    tracker: &mut HistTracker,
) -> (BlockMode, usize) {
    if plus_zero_count == n {
        return (BlockMode::AllPlusZero, 1);
    }
    let occ_len = tracker.extract_sorted_occ();
    let (dense_inner, dense_bytes) =
        select_inner_mode(n, &tracker.hist, &tracker.occ[..occ_len], 1);
    let mut best = BlockMode::Dense(dense_inner);
    let mut best_bytes = dense_bytes;

    // SparsePlusZero is legal iff 1 <= nz < n; strict lower bound on total bytes is
    // 1 + bitmap_bytes + nz + 1.
    if plus_zero_count > 0 {
        let nz = n - plus_zero_count;
        let bitmap_bytes = n.div_ceil(8);
        if 1 + bitmap_bytes + nz + 1 < best_bytes {
            tracker.hist[0] -= plus_zero_count as u16;
            let nz_occ = if tracker.hist[0] == 0 {
                &tracker.occ[1..occ_len]
            } else {
                &tracker.occ[..occ_len]
            };
            let (sparse_inner, sparse_bytes) =
                select_inner_mode(nz, &tracker.hist, nz_occ, 1 + bitmap_bytes);
            if sparse_bytes < best_bytes {
                best_bytes = sparse_bytes;
                best = BlockMode::SparsePlusZero(sparse_inner);
            }
        }
    }

    (best, best_bytes)
}

/// Populate `tracker` and validate finiteness for `words` in one pass, then select the canonical
/// block mode. Rejects all 256 non-finite BF16 words fail-closed.
fn scan_and_select_block_mode(
    words: &[u16],
    tracker: &mut HistTracker,
) -> Result<(BlockMode, usize), OboroError> {
    tracker.clear();
    let mut plus_zero_count = 0usize;
    for &w in words {
        plus_zero_count += usize::from(w == 0);
        tracker.add(((w >> 7) & 0xff) as u8);
    }
    if tracker.has_nonfinite() {
        return Err(invalid("non-finite BF16 word rejected in OBRY v2"));
    }
    Ok(select_block_mode_from_hist(
        words.len(),
        plus_zero_count,
        tracker,
    ))
}

struct EncodeScratch {
    tracker: HistTracker,
    // Max canonical block is Raw (1 + 2 * 256 = 513 B) plus 16 B unaligned store slack.
    packed: [u8; 1 + 2 * BLOCK_WORDS + 16],
    nz_words: [u16; BLOCK_WORDS],
    esc_exps: [u8; BLOCK_WORDS],
}

impl EncodeScratch {
    fn new() -> Self {
        Self {
            tracker: HistTracker::new(),
            packed: [0u8; 1 + 2 * BLOCK_WORDS + 16],
            nz_words: [0u16; BLOCK_WORDS],
            esc_exps: [0u8; BLOCK_WORDS],
        }
    }
}

struct DecodeScratch {
    tracker: HistTracker,
    codes: [u8; BLOCK_WORDS],
    nz_idx: [u8; BLOCK_WORDS],
    esc_idx: [u8; BLOCK_WORDS],
}

impl DecodeScratch {
    fn new() -> Self {
        Self {
            tracker: HistTracker::new(),
            codes: [0u8; BLOCK_WORDS],
            nz_idx: [0u8; BLOCK_WORDS],
            esc_idx: [0u8; BLOCK_WORDS],
        }
    }
}

fn unpack_small_codes(
    cur: &mut WireCursor<'_>,
    dst: &mut [u8],
    bits: u32,
) -> Result<(), OboroError> {
    if bits == 0 {
        dst.fill(0);
        return Ok(());
    }
    let payload = cur.read_exact((dst.len() * bits as usize).div_ceil(8))?;
    let mask = (1u64 << bits) - 1;
    let (mut buf, mut avail, mut idx) = (0u64, 0u32, 0usize);
    for slot in dst.iter_mut() {
        if avail < bits {
            if idx + 4 <= payload.len() {
                let word = u32::from_le_bytes(payload[idx..idx + 4].try_into().expect("4 bytes"));
                buf |= u64::from(word) << avail;
                idx += 4;
                avail += 32;
            } else {
                while avail < bits && idx < payload.len() {
                    buf |= u64::from(payload[idx]) << avail;
                    idx += 1;
                    avail += 8;
                }
            }
        }
        *slot = (buf & mask) as u8;
        buf >>= bits;
        avail -= bits;
    }
    debug_assert_eq!(idx, payload.len());
    if buf != 0 {
        return Err(invalid("nonzero OBRY v2 bit-packed padding"));
    }
    Ok(())
}

fn write_inner(
    packed: &mut [u8],
    mut at: usize,
    words: &[u16],
    mode: InnerMode,
    esc_exps: &mut [u8; BLOCK_WORDS],
) -> usize {
    let m = words.len();
    match mode {
        InnerMode::Raw => {
            for &w in words {
                let le = w.to_le_bytes();
                packed[at] = le[0];
                packed[at + 1] = le[1];
                at += 2;
            }
            at
        }
        InnerMode::ConstExp { exp } => {
            packed[at] = exp;
            at += 1;
            for &w in words {
                packed[at] = split_bf16(w).0;
                at += 1;
            }
            at
        }
        InnerMode::Window { low, e_min } => {
            let low_u32 = u32::from(low);
            let span = (1u8 << low) - 1;
            packed[at] = e_min;
            let sm_start = at + 1;
            let mut code_at = sm_start + m;
            let code_bytes = (m * usize::from(low)).div_ceil(8);
            let esc_start = code_at + code_bytes;
            let mut n_esc = 0usize;
            let (mut pending, mut used) = (0u64, 0u32);

            for (i, &w) in words.iter().enumerate() {
                let (sm, exp) = split_bf16(w);
                packed[sm_start + i] = sm;
                let diff = exp.wrapping_sub(e_min);
                let code = if diff < span {
                    diff
                } else {
                    esc_exps[n_esc] = exp;
                    n_esc += 1;
                    span
                };
                pending |= u64::from(code) << used;
                used += low_u32;
                if used >= 56 {
                    packed[code_at..code_at + 7].copy_from_slice(&pending.to_le_bytes()[..7]);
                    code_at += 7;
                    pending >>= 56;
                    used -= 56;
                }
            }
            if used > 0 {
                let tail = (used as usize).div_ceil(8);
                packed[code_at..code_at + tail].copy_from_slice(&pending.to_le_bytes()[..tail]);
                code_at += tail;
            }
            debug_assert_eq!(code_at, esc_start);
            packed[esc_start..esc_start + n_esc].copy_from_slice(&esc_exps[..n_esc]);
            esc_start + n_esc
        }
        InnerMode::Rice { k: 0, base } => write_rice_const::<0>(packed, at, words, base, esc_exps),
        InnerMode::Rice { k: 1, base } => write_rice_const::<1>(packed, at, words, base, esc_exps),
        InnerMode::Rice { k: 2, base } => write_rice_const::<2>(packed, at, words, base, esc_exps),
        InnerMode::Rice { .. } => unreachable!(),
    }
}

/// Const-specialized Escaped-Rice encoder (`K in {0, 1, 2}`) with a 4-word unrolled fast path:
/// flushing 32 bits of unary output once per 4 words guarantees `un_used <= 31` on entry so all
/// 4 codes (at most 32 bits) fit inside `u64` without per-word flush branches.
fn write_rice_const<const K: u32>(
    packed: &mut [u8],
    at: usize,
    words: &[u16],
    base: u8,
    esc_exps: &mut [u8; BLOCK_WORDS],
) -> usize {
    let m = words.len();
    let low_mask = (1u16 << K) - 1;
    let base_i16 = i16::from(base);
    packed[at] = base;
    let sm_start = at + 1;
    let low_start = sm_start + m;
    let low_bytes = (m * K as usize).div_ceil(8);
    let mut un_at = low_start + low_bytes;
    let mut n_esc = 0usize;

    let mut low_words = [0u64; 8];
    let (mut lw_idx, mut low_pending, mut low_used) = (0usize, 0u64, 0u32);
    let (mut un_pending, mut un_used) = (0u64, 0u32);

    let mut chunks = words.chunks_exact(4);
    let mut i = 0usize;
    for chunk in &mut chunks {
        let (sm0, exp0) = split_bf16(chunk[0]);
        let (sm1, exp1) = split_bf16(chunk[1]);
        let (sm2, exp2) = split_bf16(chunk[2]);
        let (sm3, exp3) = split_bf16(chunk[3]);
        packed[sm_start + i] = sm0;
        packed[sm_start + i + 1] = sm1;
        packed[sm_start + i + 2] = sm2;
        packed[sm_start + i + 3] = sm3;

        let z0 = zigzag_i16(i16::from(exp0) - base_i16);
        let z1 = zigzag_i16(i16::from(exp1) - base_i16);
        let z2 = zigzag_i16(i16::from(exp2) - base_i16);
        let z3 = zigzag_i16(i16::from(exp3) - base_i16);
        let (q0, q1, q2, q3) = (z0 >> K, z1 >> K, z2 >> K, z3 >> K);

        if (q0 | q1 | q2 | q3) < RICE_Q_ESC {
            un_pending |= 1u64 << (un_used + u32::from(q0));
            un_used += u32::from(q0) + 1;
            un_pending |= 1u64 << (un_used + u32::from(q1));
            un_used += u32::from(q1) + 1;
            un_pending |= 1u64 << (un_used + u32::from(q2));
            un_used += u32::from(q2) + 1;
            un_pending |= 1u64 << (un_used + u32::from(q3));
            un_used += u32::from(q3) + 1;
            if K > 0 {
                let l4 = u64::from(z0 & low_mask)
                    | (u64::from(z1 & low_mask) << K)
                    | (u64::from(z2 & low_mask) << (2 * K))
                    | (u64::from(z3 & low_mask) << (3 * K));
                low_pending |= l4 << low_used;
                low_used += 4 * K;
            }
        } else {
            for (exp, z, q) in [
                (exp0, z0, q0),
                (exp1, z1, q1),
                (exp2, z2, q2),
                (exp3, z3, q3),
            ] {
                let lv = if q < RICE_Q_ESC {
                    un_pending |= 1u64 << (un_used + u32::from(q));
                    un_used += u32::from(q) + 1;
                    z & low_mask
                } else {
                    un_used += u32::from(RICE_Q_ESC);
                    esc_exps[n_esc] = exp;
                    n_esc += 1;
                    0
                };
                if K > 0 {
                    low_pending |= u64::from(lv) << low_used;
                    low_used += K;
                }
            }
        }
        if K > 0 && low_used == 64 {
            low_words[lw_idx] = low_pending;
            lw_idx += 1;
            low_pending = 0;
            low_used = 0;
        }
        if un_used >= 32 {
            packed[un_at..un_at + 4].copy_from_slice(&(un_pending as u32).to_le_bytes());
            un_at += 4;
            un_pending >>= 32;
            un_used -= 32;
        }
        i += 4;
    }

    for &w in chunks.remainder() {
        let (sm, exp) = split_bf16(w);
        packed[sm_start + i] = sm;
        i += 1;
        let z = zigzag_i16(i16::from(exp) - base_i16);
        let q = z >> K;
        let lv = if q < RICE_Q_ESC {
            un_pending |= 1u64 << (un_used + u32::from(q));
            un_used += u32::from(q) + 1;
            z & low_mask
        } else {
            un_used += u32::from(RICE_Q_ESC);
            esc_exps[n_esc] = exp;
            n_esc += 1;
            0
        };
        if K > 0 {
            low_pending |= u64::from(lv) << low_used;
            low_used += K;
        }
        if un_used >= 32 {
            packed[un_at..un_at + 4].copy_from_slice(&(un_pending as u32).to_le_bytes());
            un_at += 4;
            un_pending >>= 32;
            un_used -= 32;
        }
    }

    if K > 0 {
        if low_used > 0 {
            low_words[lw_idx] = low_pending;
            lw_idx += 1;
        }
        let mut copied = 0usize;
        for &word in &low_words[..lw_idx] {
            let take = (low_bytes - copied).min(8);
            packed[low_start + copied..low_start + copied + take]
                .copy_from_slice(&word.to_le_bytes()[..take]);
            copied += take;
        }
        debug_assert_eq!(copied, low_bytes);
    }
    if un_used > 0 {
        let tail = (un_used as usize).div_ceil(8);
        packed[un_at..un_at + tail].copy_from_slice(&un_pending.to_le_bytes()[..tail]);
        un_at += tail;
    }
    packed[un_at..un_at + n_esc].copy_from_slice(&esc_exps[..n_esc]);
    un_at + n_esc
}

/// Decode one inner stream into `dst`, populating `scratch.tracker` and returning
/// `(parsed_inner_mode, plus_zero_count_in_dst)` in a single pass.
fn read_inner(
    cur: &mut WireCursor<'_>,
    inner_id: u8,
    dst: &mut [u16],
    scratch: &mut DecodeScratch,
) -> Result<(InnerMode, usize), OboroError> {
    let m = dst.len();
    scratch.tracker.clear();
    let mut plus_zeros = 0usize;

    match inner_id {
        0 => {
            let raw = cur.read_exact(m * 2)?;
            for (slot, chunk) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                let w = u16::from_le_bytes([chunk[0], chunk[1]]);
                if is_nonfinite_bf16(w) {
                    return Err(invalid("non-finite BF16 word rejected in OBRY v2"));
                }
                if w == 0 {
                    plus_zeros += 1;
                }
                scratch.tracker.add(((w >> 7) & 0xff) as u8);
                *slot = w;
            }
            Ok((InnerMode::Raw, plus_zeros))
        }
        1 => {
            let exp = cur.read_u8()?;
            if exp == 255 {
                return Err(invalid("non-finite BF16 exponent rejected in OBRY v2"));
            }
            let sms = cur.read_exact(m)?;
            scratch.tracker.add_count(exp, m as u16);
            if exp == 0 {
                for (slot, &sm) in dst.iter_mut().zip(sms) {
                    if sm == 0 {
                        plus_zeros += 1;
                    }
                    *slot = join_bf16(sm, 0);
                }
            } else {
                for (slot, &sm) in dst.iter_mut().zip(sms) {
                    *slot = join_bf16(sm, exp);
                }
            }
            Ok((InnerMode::ConstExp { exp }, plus_zeros))
        }
        2..=4 => {
            let low = inner_id;
            let span = (1u8 << low) - 1;
            let e_min = cur.read_u8()?;
            if usize::from(e_min) > 255 - usize::from(span) {
                return Err(invalid("invalid OBRY v2 window base exponent"));
            }
            let sms = cur.read_exact(m)?;
            unpack_small_codes(cur, &mut scratch.codes[..m], u32::from(low))?;
            let mut n_esc = 0usize;
            for &c in &scratch.codes[..m] {
                n_esc += usize::from(c == span);
            }
            let esc_exps = cur.read_exact(n_esc)?;
            let mut esc_at = 0usize;
            for ((slot, &sm), &c) in dst.iter_mut().zip(sms).zip(&scratch.codes[..m]) {
                let exp = if c < span {
                    e_min + c
                } else {
                    let e = esc_exps[esc_at];
                    esc_at += 1;
                    if e == 255 || e.wrapping_sub(e_min) < span {
                        return Err(invalid("invalid or noncanonical OBRY v2 escaped exponent"));
                    }
                    e
                };
                let w = join_bf16(sm, exp);
                if w == 0 {
                    plus_zeros += 1;
                }
                scratch.tracker.add(exp);
                *slot = w;
            }
            Ok((InnerMode::Window { low, e_min }, plus_zeros))
        }
        5 => read_rice_const::<0>(cur, dst, scratch),
        6 => read_rice_const::<1>(cur, dst, scratch),
        7 => read_rice_const::<2>(cur, dst, scratch),
        _ => Err(invalid("invalid OBRY v2 inner mode")),
    }
}

/// Const-specialized Escaped-Rice decoder (`K in {0, 1, 2}`) with a 4-word unrolled fast path:
/// refilling `un_buf` to `un_avail >= 32` once per 4 words guarantees all 4 codes (`<= 32` bits)
/// fit without per-word truncation checks, and `low_bytes` is indexed directly without a bitbuffer.
fn read_rice_const<const K: u32>(
    cur: &mut WireCursor<'_>,
    dst: &mut [u16],
    scratch: &mut DecodeScratch,
) -> Result<(InnerMode, usize), OboroError> {
    let m = dst.len();
    let base = cur.read_u8()?;
    if base == 255 {
        return Err(invalid("non-finite OBRY v2 Rice base exponent"));
    }
    let sms = cur.read_exact(m)?;
    let low_bytes = cur.read_exact((m * K as usize).div_ceil(8))?;
    if K > 0 {
        let low_rem = (m * K as usize) & 7;
        if low_rem != 0 && (low_bytes[low_bytes.len() - 1] >> low_rem) != 0 {
            return Err(invalid("nonzero OBRY v2 bit-packed padding"));
        }
    }

    let mut rice_lut = [0xffu8; 32];
    let lut_len = usize::from(RICE_Q_ESC) << K;
    for (z, slot) in rice_lut.iter_mut().take(lut_len).enumerate() {
        let e_i16 = i16::from(base) + unzigzag_i16(z as u16);
        if (0..=254).contains(&e_i16) {
            *slot = e_i16 as u8;
        }
    }

    let rem = cur.remaining_bytes();
    let (mut un_idx, mut un_buf, mut un_avail) = (0usize, 0u64, 0u32);
    let mut bits_consumed = 0usize;
    let mut n_esc = 0usize;
    let mut plus_zeros = 0usize;
    let mut i = 0usize;

    // Fast 4-word path: `un_avail >= 32` guarantees all 4 unary codes fit without truncation checks.
    while i + 4 <= m {
        if un_avail < 32 {
            if un_idx + 4 <= rem.len() {
                let word = u32::from_le_bytes(rem[un_idx..un_idx + 4].try_into().expect("4 bytes"));
                un_buf |= u64::from(word) << un_avail;
                un_idx += 4;
                un_avail += 32;
            } else {
                break;
            }
        }
        let lows: [usize; 4] = if K == 0 {
            [0, 0, 0, 0]
        } else if K == 1 {
            let b = low_bytes[i >> 3] >> ((i & 7) as u32);
            [
                usize::from(b & 1),
                usize::from((b >> 1) & 1),
                usize::from((b >> 2) & 1),
                usize::from((b >> 3) & 1),
            ]
        } else {
            let b = low_bytes[i >> 2];
            [
                usize::from(b & 3),
                usize::from((b >> 2) & 3),
                usize::from((b >> 4) & 3),
                usize::from((b >> 6) & 3),
            ]
        };
        for (j, low) in lows.into_iter().enumerate() {
            let tz = un_buf.trailing_zeros();
            if tz < u32::from(RICE_Q_ESC) {
                let take = tz + 1;
                un_buf >>= take;
                un_avail -= take;
                bits_consumed += take as usize;
                let exp = rice_lut[((tz as usize) << K) | low];
                if exp == 0xff {
                    return Err(invalid("out-of-range OBRY v2 Rice exponent"));
                }
                let w = join_bf16(sms[i + j], exp);
                plus_zeros += usize::from(w == 0);
                scratch.tracker.add(exp);
                dst[i + j] = w;
            } else {
                if low != 0 {
                    return Err(invalid("nonzero OBRY v2 Rice low bits on escaped row"));
                }
                un_buf >>= u32::from(RICE_Q_ESC);
                un_avail -= u32::from(RICE_Q_ESC);
                bits_consumed += usize::from(RICE_Q_ESC);
                scratch.esc_idx[n_esc] = (i + j) as u8;
                n_esc += 1;
            }
        }
        i += 4;
    }

    // Scalar tail with full truncation checks.
    while i < m {
        if un_avail < u32::from(RICE_Q_ESC) {
            while un_avail < u32::from(RICE_Q_ESC) && un_idx < rem.len() {
                un_buf |= u64::from(rem[un_idx]) << un_avail;
                un_idx += 1;
                un_avail += 8;
            }
        }
        let low = if K == 0 {
            0
        } else if K == 1 {
            usize::from((low_bytes[i >> 3] >> (i & 7)) & 1)
        } else {
            usize::from((low_bytes[i >> 2] >> ((i & 3) * 2)) & 3)
        };
        let tz = un_buf.trailing_zeros();
        if tz < u32::from(RICE_Q_ESC) {
            let take = tz + 1;
            if un_avail < take {
                return Err(invalid("truncated OBRY v2 Rice unary code"));
            }
            un_buf >>= take;
            un_avail -= take;
            bits_consumed += take as usize;
            let exp = rice_lut[((tz as usize) << K) | low];
            if exp == 0xff {
                return Err(invalid("out-of-range OBRY v2 Rice exponent"));
            }
            let w = join_bf16(sms[i], exp);
            plus_zeros += usize::from(w == 0);
            scratch.tracker.add(exp);
            dst[i] = w;
        } else {
            if un_avail < u32::from(RICE_Q_ESC) {
                return Err(invalid("truncated OBRY v2 Rice unary escape"));
            }
            if low != 0 {
                return Err(invalid("nonzero OBRY v2 Rice low bits on escaped row"));
            }
            un_buf >>= u32::from(RICE_Q_ESC);
            un_avail -= u32::from(RICE_Q_ESC);
            bits_consumed += usize::from(RICE_Q_ESC);
            scratch.esc_idx[n_esc] = i as u8;
            n_esc += 1;
        }
        i += 1;
    }

    let unary_bytes = bits_consumed.div_ceil(8);
    let rem_bits = bits_consumed & 7;
    if rem_bits != 0 && (rem[unary_bytes - 1] >> rem_bits) != 0 {
        return Err(invalid("nonzero OBRY v2 Rice unary padding"));
    }
    cur.read_exact(unary_bytes)?;

    let esc_exps = cur.read_exact(n_esc)?;
    let base_i16 = i16::from(base);
    for (&idx_u8, &e) in scratch.esc_idx[..n_esc].iter().zip(esc_exps) {
        if e == 255 || (zigzag_i16(i16::from(e) - base_i16) >> K) < RICE_Q_ESC {
            return Err(invalid("invalid or noncanonical OBRY v2 Rice escape"));
        }
        let idx = usize::from(idx_u8);
        let w = join_bf16(sms[idx], e);
        plus_zeros += usize::from(w == 0);
        scratch.tracker.add(e);
        dst[idx] = w;
    }
    Ok((InnerMode::Rice { k: K as u8, base }, plus_zeros))
}

/// Append one canonical `OBRY` v2 block (`1 <= block.len() <= BLOCK_WORDS`), returning `Ok(false)`
/// if `dst` reaches `budget` (so the caller falls back to `OBRY` v1).
#[inline]
fn write_one_block(
    dst: &mut Vec<u8>,
    block: &[u16],
    budget: usize,
    scratch: &mut EncodeScratch,
) -> Result<bool, OboroError> {
    let (mode, expected_bytes) = scan_and_select_block_mode(block, &mut scratch.tracker)?;
    scratch.packed[0] = mode.tag();
    let end = match mode {
        BlockMode::AllPlusZero => 1,
        BlockMode::Dense(inner) => {
            write_inner(&mut scratch.packed, 1, block, inner, &mut scratch.esc_exps)
        }
        BlockMode::SparsePlusZero(inner) => {
            let bitmap_bytes = block.len().div_ceil(8);
            scratch.packed[1..1 + bitmap_bytes].fill(0);
            let mut nz = 0usize;
            for (i, &w) in block.iter().enumerate() {
                if w != 0 {
                    scratch.packed[1 + (i >> 3)] |= 1u8 << (i & 7);
                    scratch.nz_words[nz] = w;
                    nz += 1;
                }
            }
            write_inner(
                &mut scratch.packed,
                1 + bitmap_bytes,
                &scratch.nz_words[..nz],
                inner,
                &mut scratch.esc_exps,
            )
        }
    };
    debug_assert_eq!(end, expected_bytes);
    dst.extend_from_slice(&scratch.packed[..end]);
    Ok(dst.len() < budget)
}

fn read_blocks_into(
    cur: &mut WireCursor<'_>,
    total_words: usize,
    dst: &mut Vec<u16>,
) -> Result<(), OboroError> {
    dst.resize(total_words, 0);
    let mut scratch = DecodeScratch::new();
    let mut nz_words = [0u16; BLOCK_WORDS];

    for block in dst.chunks_mut(BLOCK_WORDS) {
        let n = block.len();
        let tag = cur.read_u8()?;
        if tag > MAX_TAG {
            return Err(invalid("reserved OBRY v2 block tag"));
        }
        if tag == TAG_ZERO {
            block.fill(0);
            continue;
        }
        let (parsed_mode, plus_zeros) = if tag < TAG_SPARSE_BASE {
            let inner_id = tag - TAG_DENSE_BASE;
            let (inner, pz) = read_inner(cur, inner_id, block, &mut scratch)?;
            (BlockMode::Dense(inner), pz)
        } else {
            let inner_id = tag - TAG_SPARSE_BASE;
            let bitmap_bytes = n.div_ceil(8);
            let bitmap = cur.read_exact(bitmap_bytes)?;
            let rem_bits = n & 7;
            if rem_bits != 0 && (bitmap[bitmap_bytes - 1] >> rem_bits) != 0 {
                return Err(invalid("nonzero OBRY v2 sparse bitmap padding"));
            }
            let mut nz = 0usize;
            for (byte_i, &b) in bitmap.iter().enumerate() {
                let mut m = b;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    scratch.nz_idx[nz] = ((byte_i << 3) + bit) as u8;
                    nz += 1;
                    m &= m - 1;
                }
            }
            if nz == 0 || nz >= n {
                return Err(invalid("noncanonical OBRY v2 sparse nonzero count"));
            }
            let (inner, sub_pz) = read_inner(cur, inner_id, &mut nz_words[..nz], &mut scratch)?;
            if sub_pz != 0 {
                return Err(invalid("canonical +0.0 word inside OBRY v2 sparse stream"));
            }
            block.fill(0);
            for (&idx, &w) in scratch.nz_idx[..nz].iter().zip(&nz_words[..nz]) {
                block[usize::from(idx)] = w;
            }
            let pz = n - nz;
            scratch.tracker.add_count(0, pz as u16);
            (BlockMode::SparsePlusZero(inner), pz)
        };
        if select_block_mode_from_hist(n, plus_zeros, &mut scratch.tracker).0 != parsed_mode {
            return Err(invalid("noncanonical OBRY v2 block mode or parameter"));
        }
    }
    Ok(())
}

/// Encode `served_outputs` into a reusable `out` buffer as canonical `OBRY` v2 when strictly
/// shorter than raw `OBRY` v1, and as `OBRY` v1 otherwise. Rejects all 256 non-finite BF16 words.
pub fn encode_obry_v2_into(
    served_outputs: &[Vec<u16>],
    rows: usize,
    cap: usize,
    out: &mut Vec<u8>,
) -> Result<(), OboroError> {
    encode_obry_rows_into(served_outputs.iter().map(Vec::as_slice), rows, cap, out)
}

pub(super) fn encode_obry_rows_into<'a>(
    served_outputs: impl ExactSizeIterator<Item = &'a [u16]> + Clone,
    rows: usize,
    cap: usize,
    out: &mut Vec<u8>,
) -> Result<(), OboroError> {
    if served_outputs.len() == 0 || rows == 0 {
        return Err(invalid("empty OBRY output statement"));
    }
    if served_outputs.clone().any(|r| r.len() != rows) {
        return Err(invalid("OBRY position row width differs from tile rows"));
    }
    let raw_payload = served_outputs
        .len()
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| invalid("OBRY payload size overflow"))?;
    let raw_total = raw_payload
        .checked_add(HEADER_BYTES)
        .ok_or_else(|| invalid("OBRY frame size overflow"))?;
    check_size(raw_total, cap)?;

    out.clear();
    out.reserve((raw_total * 3) / 4);
    out.extend_from_slice(&OBRY_MAGIC);
    out.extend_from_slice(&[OBRY_PACKED_VERSION, 0, 0, 0]);
    out.extend_from_slice(&0u64.to_le_bytes());

    // Stream position rows cleanly across 256-word block boundaries without flattening.
    let mut scratch = EncodeScratch::new();
    let mut flat_block = [0u16; BLOCK_WORDS];
    let mut buffered = 0usize;
    let mut shortened = true;
    'encode: for mut slice in served_outputs.clone() {
        if buffered > 0 {
            let take = (BLOCK_WORDS - buffered).min(slice.len());
            flat_block[buffered..buffered + take].copy_from_slice(&slice[..take]);
            buffered += take;
            slice = &slice[take..];
            if buffered == BLOCK_WORDS {
                if !write_one_block(out, &flat_block, raw_total, &mut scratch)? {
                    shortened = false;
                    break 'encode;
                }
                buffered = 0;
            }
        }
        let mut full = slice.chunks_exact(BLOCK_WORDS);
        for chunk in &mut full {
            if !write_one_block(out, chunk, raw_total, &mut scratch)? {
                shortened = false;
                break 'encode;
            }
        }
        let rem = full.remainder();
        if !rem.is_empty() {
            flat_block[..rem.len()].copy_from_slice(rem);
            buffered = rem.len();
        }
    }
    if shortened
        && buffered > 0
        && !write_one_block(out, &flat_block[..buffered], raw_total, &mut scratch)?
    {
        shortened = false;
    }

    if shortened {
        let payload = (out.len() - HEADER_BYTES) as u64;
        out[8..16].copy_from_slice(&payload.to_le_bytes());
        return Ok(());
    }

    // Fallback to raw OBRY v1 (still validating finiteness of every word!).
    out.clear();
    out.reserve(raw_total);
    out.extend_from_slice(&OBRY_MAGIC);
    out.extend_from_slice(&[1, 0, 0, 0]);
    out.extend_from_slice(&(raw_payload as u64).to_le_bytes());
    for row in served_outputs {
        for &w in row {
            if is_nonfinite_bf16(w) {
                return Err(invalid("non-finite BF16 word rejected in OBRY v1"));
            }
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    Ok(())
}

/// Encode `served_outputs` into a fresh canonical `OBRY` v2 (or fallback `OBRY` v1) frame.
pub fn encode_obry_v2(
    served_outputs: &[Vec<u16>],
    rows: usize,
    cap: usize,
) -> Result<Vec<u8>, OboroError> {
    let mut out = Vec::new();
    encode_obry_v2_into(served_outputs, rows, cap, &mut out)?;
    Ok(out)
}

/// Decode an `OBRY` v2 (strictly shorter than raw v1) or canonical fallback `OBRY` v1
/// served-output frame into a reusable flat `Vec<u16>` of length `positions * rows`, rejecting
/// all non-finite words and non-canonical encodings fail-closed.
pub fn decode_obry_v2_into(
    bytes: &[u8],
    positions: usize,
    rows: usize,
    cap: usize,
    flat_dst: &mut Vec<u16>,
) -> Result<(), OboroError> {
    if positions == 0 || rows == 0 {
        return Err(invalid("invalid OBRY dimensions"));
    }
    let total_words = positions
        .checked_mul(rows)
        .ok_or_else(|| invalid("OBRY word count overflow"))?;
    let raw_payload = total_words
        .checked_mul(2)
        .ok_or_else(|| invalid("OBRY payload size overflow"))?;
    let raw_total = raw_payload
        .checked_add(HEADER_BYTES)
        .ok_or_else(|| invalid("OBRY frame size overflow"))?;
    check_size(raw_total, cap)?;

    let version = if bytes.get(4) == Some(&OBRY_PACKED_VERSION) {
        OBRY_PACKED_VERSION
    } else {
        1
    };
    let mut cur = open_frame(bytes, OBRY_MAGIC, version, cap)?;
    if (version == 1 && bytes.len() != raw_total)
        || (version == OBRY_PACKED_VERSION && bytes.len() >= raw_total)
    {
        return Err(invalid("wrong OBRY frame extent"));
    }

    if version == OBRY_PACKED_VERSION {
        read_blocks_into(&mut cur, total_words, flat_dst)?;
    } else {
        let slice = cur.read_exact(raw_payload)?;
        flat_dst.clear();
        flat_dst.reserve(total_words);
        for chunk in slice.chunks_exact(2) {
            let word = u16::from_le_bytes([chunk[0], chunk[1]]);
            if is_nonfinite_bf16(word) {
                return Err(invalid("non-finite BF16 word rejected in OBRY v1"));
            }
            flat_dst.push(word);
        }
        // Enforce strict global bijection: OBRY v1 fallback is canonical iff OBRY v2 is not
        // strictly shorter than raw OBRY v1.
        let mut tracker = HistTracker::new();
        let mut packed_total = HEADER_BYTES;
        for block in flat_dst.chunks(BLOCK_WORDS) {
            packed_total += scan_and_select_block_mode(block, &mut tracker)?.1;
        }
        if packed_total < raw_total {
            return Err(invalid(
                "noncanonical OBRY v1 fallback when OBRY v2 is strictly shorter",
            ));
        }
    }
    cur.ensure_empty(None)?;
    Ok(())
}

/// Decode an `OBRY` v2 or canonical fallback `OBRY` v1 frame into position-major `Vec<Vec<u16>>`.
pub fn decode_obry_v2(
    bytes: &[u8],
    positions: usize,
    rows: usize,
    cap: usize,
) -> Result<Vec<Vec<u16>>, OboroError> {
    let mut flat = Vec::new();
    decode_obry_v2_into(bytes, positions, rows, cap, &mut flat)?;
    Ok(flat.chunks_exact(rows).map(<[u16]>::to_vec).collect())
}

/// 4-run parallel SHA-512 tree digest of a canonical `OBRY` v2/v1 frame under domain
/// `OBORO-OBRY-frame-v2` (strictly domain-separated from `OBORO-OBRY-frame-v1`).
pub fn obry_v2_frame_digest(frame: &[u8]) -> [u8; 64] {
    let quarter = frame.len() / 4;
    let (a, rest) = frame.split_at(quarter);
    let (b, rest) = rest.split_at(quarter);
    let (c, d) = rest.split_at(quarter);
    let mut h = Sha512::new();
    h.update(b"OBORO-OBRY-frame-v2");
    h.update(&(frame.len() as u64).to_le_bytes());
    for part in oboro_core::sha512::sha512_four_with::<crate::PublicWordCompressor>([a, b, c, d]) {
        h.update(&part);
    }
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip_and_biject(rows: &[Vec<u16>]) -> Vec<u8> {
        let width = rows[0].len();
        let cap = 32 << 20;
        let frame = encode_obry_v2(rows, width, cap).unwrap();
        let decoded = decode_obry_v2(&frame, rows.len(), width, cap).unwrap();
        assert_eq!(decoded, rows);
        let reencoded = encode_obry_v2(&decoded, width, cap).unwrap();
        assert_eq!(reencoded, frame);
        let mut dirty = vec![0xbeefu16; rows.len() * width + 11];
        decode_obry_v2_into(&frame, rows.len(), width, cap, &mut dirty).unwrap();
        let expected_flat: Vec<u16> = rows.iter().flatten().copied().collect();
        assert_eq!(dirty, expected_flat);
        frame
    }

    #[test]
    fn sparse_window_matches_exhaustive_scan_across_all_spans() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut tracker = HistTracker::new();
        // Fixed edge cases first (singletons at 0/254, boundary ties, disjoint clusters).
        let edge_cases: [&[u8]; 6] = [
            &[0],
            &[254],
            &[0, 254],
            &[0, 2, 3],
            &[10, 11],
            &[250, 252, 254],
        ];
        for exps in edge_cases {
            tracker.clear();
            for &e in exps {
                tracker.add(e);
            }
            let occ_len = tracker.extract_sorted_occ();
            for span in [3usize, 7, 15] {
                let fast = best_window_sparse(&tracker.hist, &tracker.occ[..occ_len], span);
                let mut ref_cnt = 0usize;
                let mut ref_e = 0u8;
                for e in 0..=(255 - span) {
                    let s: usize = tracker.hist[e..e + span]
                        .iter()
                        .map(|&c| usize::from(c))
                        .sum();
                    if s > ref_cnt {
                        ref_cnt = s;
                        ref_e = e as u8;
                    }
                }
                assert_eq!(fast, (ref_e, ref_cnt));
            }
        }
        // 2,000 randomized histograms across full [0..=254] and narrow concentrated ranges.
        for case in 0..2_000 {
            tracker.clear();
            let count = ((next() % 256) + 1) as usize;
            let narrow = (case & 1) == 0;
            for _ in 0..count {
                let e = if narrow {
                    (120 + (next() % 16)) as u8
                } else {
                    (next() % 255) as u8
                };
                tracker.add(e);
            }
            let occ_len = tracker.extract_sorted_occ();
            for span in [3usize, 7, 15] {
                let fast = best_window_sparse(&tracker.hist, &tracker.occ[..occ_len], span);
                let mut ref_cnt = 0usize;
                let mut ref_e = 0u8;
                for e in 0..=(255 - span) {
                    let s: usize = tracker.hist[e..e + span]
                        .iter()
                        .map(|&c| usize::from(c))
                        .sum();
                    if s > ref_cnt {
                        ref_cnt = s;
                        ref_e = e as u8;
                    }
                }
                assert_eq!(fast, (ref_e, ref_cnt));
            }
        }
    }

    #[test]
    fn exhaustive_all_65280_finite_bf16_roundtrip_and_256_nonfinite_rejected() {
        let finite: Vec<u16> = (0..=u16::MAX).filter(|&w| !is_nonfinite_bf16(w)).collect();
        assert_eq!(finite.len(), 65_280);
        let rows: Vec<Vec<u16>> = finite.chunks_exact(256).map(<[u16]>::to_vec).collect();
        let frame = roundtrip_and_biject(&rows);
        assert_eq!(frame[4], OBRY_PACKED_VERSION);
        assert!(frame.len() < HEADER_BYTES + 2 * 65_280);

        for nonfin in (0..=u16::MAX).filter(|&w| is_nonfinite_bf16(w)) {
            let mut bad = vec![0x3f80u16; 8];
            bad[3] = nonfin;
            assert!(
                encode_obry_v2(&[bad], 8, 1 << 20).is_err(),
                "non-finite {nonfin:#06x} accepted by encode_obry_v2"
            );
        }
    }

    #[test]
    fn signed_zero_preservation_ragged_heights_and_all_mode_families() {
        // 1. All +0.0 -> tag 0 (AllPlusZero)
        let f_zero = roundtrip_and_biject(&[vec![0x0000u16; 256]]);
        assert_eq!(f_zero[4], OBRY_PACKED_VERSION);
        assert_eq!(f_zero[16], TAG_ZERO);
        assert_eq!(f_zero.len(), HEADER_BYTES + 1);

        // 2. All -0.0 (0x8000) -> Dense(ConstExp(0)), NEVER collapsed to +0.0!
        let f_negzero = roundtrip_and_biject(&[vec![0x8000u16; 256]]);
        assert_eq!(f_negzero[4], OBRY_PACKED_VERSION);
        assert_eq!(f_negzero[16], TAG_DENSE_BASE + 1);

        // 3. Mixed +0.0 and -0.0 -> SparsePlusZero(ConstExp(0)), bit-exact!
        let mut mix_zero = vec![0x0000u16; 256];
        for i in (0..256).step_by(4) {
            mix_zero[i] = 0x8000;
        }
        let f_mix = roundtrip_and_biject(&[mix_zero]);
        assert_eq!(f_mix[4], OBRY_PACKED_VERSION);
        assert_eq!(f_mix[16], TAG_SPARSE_BASE + 1);

        // 4. Dense Window (3 exponents 125..=127 uniformly distributed -> Window(low=2) beats Rice)
        let win_block: Vec<u16> = (0..256)
            .map(|i| join_bf16((i as u8).wrapping_mul(37), 125 + (i % 3) as u8))
            .collect();
        let f_win = roundtrip_and_biject(&[win_block]);
        assert_eq!(f_win[16], TAG_DENSE_BASE + 2);

        // 5. Dense Rice (peaked Gaussian-like exponent distribution around 126)
        let rice_block: Vec<u16> = (0..256)
            .map(|i| {
                let exp = match i % 16 {
                    0..=6 => 126,
                    7..=10 => 127,
                    11..=13 => 125,
                    14 => 124,
                    _ => 110, // escape
                };
                join_bf16((i as u8).wrapping_mul(53), exp)
            })
            .collect();
        let f_rice = roundtrip_and_biject(&[rice_block]);
        assert!((TAG_DENSE_BASE + 5..=TAG_DENSE_BASE + 7).contains(&f_rice[16]));

        // 6. SparsePlusZero + Rice (60% +0.0, 40% peaked exponents)
        let sparse_rice: Vec<u16> = (0..256)
            .map(|i| {
                if i % 5 < 3 {
                    0x0000
                } else {
                    let exp = match (i / 5) % 8 {
                        0..=3 => 126,
                        4..=5 => 127,
                        6 => 125,
                        _ => 100,
                    };
                    join_bf16((i as u8).wrapping_mul(29), exp)
                }
            })
            .collect();
        let f_srice = roundtrip_and_biject(&[sparse_rice]);
        assert!(f_srice[16] >= TAG_SPARSE_BASE);

        // 7. Incompressible uniform finite exponents -> falls back cleanly to OBRY v1!
        let mut seed = 0xdead_beef_cafe_babeu64;
        let uniform: Vec<u16> = (0..256)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let exp = ((seed >> 48) % 255) as u8;
                let sm = ((seed >> 32) & 0xff) as u8;
                join_bf16(sm, exp)
            })
            .collect();
        let f_v1 = roundtrip_and_biject(&[uniform]);
        assert_eq!(f_v1[4], 1);
        assert_eq!(f_v1.len(), HEADER_BYTES + 512);

        // 8. Ragged position/row shapes spanning multiple 256-word block boundaries.
        for (positions, rows) in [
            (1, 1),
            (1, 7),
            (1, 8),
            (1, 9),
            (1, 255),
            (1, 257),
            (3, 17),
            (5, 100),
            (7, 130),
        ] {
            let mut mat = Vec::with_capacity(positions);
            for p in 0..positions {
                let mut r = Vec::with_capacity(rows);
                for o in 0..rows {
                    let idx = p * rows + o;
                    let w = if idx % 7 == 0 {
                        0x0000
                    } else if idx % 13 == 0 {
                        0x8000
                    } else {
                        join_bf16((idx as u8).wrapping_mul(19), 124 + (idx % 5) as u8)
                    };
                    r.push(w);
                }
                mat.push(r);
            }
            roundtrip_and_biject(&mat);
        }
    }
}
