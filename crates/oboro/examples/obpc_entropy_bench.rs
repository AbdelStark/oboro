//! Wave 1 empirical entropy and lossless codec benchmark for OBPC diagonal claims frames.
//!
//! Zero external crates. Uses real Llama 3.1 8B layer-0 activation fixtures under
//! `docs/measurements/llama31-8b-layer0-q/` plus realistic BF16 weight/activation
//! distributions covering all eight Llama 3.1 8B projection roles and grids from
//! RFC-0009 and `docs/measurements/llama31-8b-public-singleton.json`.
//!
//! Run with:
//! `CARGO_TARGET_DIR=/tmp/oboro-target-receipt-diet cargo run --release --locked --offline -p oboro --example obpc_entropy_bench`
//! Pass `--json` to emit a machine-readable CPU-host measurement report.

use oboro::core::WireCursor;
use oboro::ir::native_fp::Bf16ProjectionContractions;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic PRNG & realistic BF16 distribution generators
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn uniform01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 + 0.5;
        u * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform01();
        let u2 = self.uniform01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn f64_to_bf16(x: f64) -> u16 {
    let f = x as f32;
    if !f.is_finite() {
        return 0;
    }
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    let bf = (rounded >> 16) as u16;
    if (bf & 0x7f80) == 0x7f80 {
        (bf & 0x8000) | 0x7f7f
    } else {
        bf
    }
}

fn load_bf16_file(path: &Path) -> Vec<u16> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(raw.len() % 2, 0);
    raw.chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

/// Generate a realistic Llama 3.1 8B BF16 weight matrix of shape `(rows, k)`.
fn gen_weights(rng: &mut Rng, rows: usize, k: usize, sigma: f64, heavy_tail: bool) -> Vec<u16> {
    let mut out = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let row_scale = if heavy_tail && (r % 33 == 7) {
            2.8
        } else if heavy_tail && (r % 128 < 4) {
            1.7
        } else {
            1.0
        };
        let s = sigma * row_scale;
        for _ in 0..k {
            let mut v = rng.normal() * s;
            if heavy_tail && (rng.next_u64() & 0xff) == 0 {
                v *= 3.5;
            }
            out.push(f64_to_bf16(v));
        }
    }
    out
}

fn gen_activation(
    rng: &mut Rng,
    k: usize,
    sigma: f64,
    outlier_prob: f64,
    outlier_mult: f64,
    zero_prob: f64,
) -> Vec<u16> {
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let u = rng.uniform01();
        if u < zero_prob {
            out.push(0);
            continue;
        }
        let mut v = rng.normal() * sigma;
        if u < zero_prob + outlier_prob {
            v *= outlier_mult;
        }
        out.push(f64_to_bf16(v));
    }
    out
}

fn compute_diagonals(
    weights: &[u16],
    input: &[u16],
    rows: usize,
) -> (usize, usize, usize, Vec<i32>) {
    let c = Bf16ProjectionContractions::from_operands(weights, input).expect("exact contractions");
    let dw = c.weight_grid.len();
    let dx = c.input_grid.len();
    let width = dw + dx - 1;
    let diags = c.diagonals().expect("exact diagonals");
    assert_eq!(diags.len(), rows * width);
    (dw, dx, width, diags)
}

#[inline(always)]
fn zigzag_enc(n: i32) -> u32 {
    ((n as u32) << 1) ^ ((n >> 31) as u32)
}

#[inline(always)]
fn zigzag_dec(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

#[inline(always)]
fn bit_width(v: u32) -> u32 {
    u32::BITS - v.leading_zeros()
}

// ---------------------------------------------------------------------------
// Empirical Shannon entropy & cross-diagonal correlation analysis
// ---------------------------------------------------------------------------

fn shannon_entropy_bits(values: &[u32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for &v in values {
        *counts.entry(v).or_insert(0) += 1;
    }
    let n = values.len() as f64;
    let mut h = 0.0;
    for &c in counts.values() {
        let p = c as f64 / n;
        h -= p * p.log2();
    }
    h
}

fn bitlen_model_entropy(values: &[u32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 33];
    let mut extra_sum = 0usize;
    for &v in values {
        let l = bit_width(v) as usize;
        counts[l] += 1;
        if l >= 2 {
            extra_sum += l - 1;
        }
    }
    let n = values.len() as f64;
    let mut h_len = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            h_len -= p * p.log2();
        }
    }
    h_len + (extra_sum as f64 / n)
}

#[inline]
fn msb2_split(v: u32) -> (usize, usize) {
    if v < 4 {
        (v as usize, 0)
    } else {
        let l = bit_width(v) as usize;
        let top = ((v >> (l - 2)) & 1) as usize;
        let sym = 2 * l - 2 + top;
        (sym, l - 2)
    }
}

fn msb2_model_entropy(values: &[u32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 66];
    let mut extra_sum = 0usize;
    for &v in values {
        let (sym, extra) = msb2_split(v);
        counts[sym] += 1;
        extra_sum += extra;
    }
    let n = values.len() as f64;
    let mut h_sym = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            h_sym -= p * p.log2();
        }
    }
    h_sym + (extra_sum as f64 / n)
}

fn adjacent_diagonal_mi(sums: &[i32], rows: usize, width: usize) -> f64 {
    if width < 2 || rows == 0 {
        return 0.0;
    }
    let mut total_mi = 0.0;
    let n = rows as f64;
    for s in 0..width - 1 {
        let mut joint = [[0usize; 33]; 33];
        let mut cx = [0usize; 33];
        let mut cy = [0usize; 33];
        for r in 0..rows {
            let lx = bit_width(zigzag_enc(sums[r * width + s])) as usize;
            let ly = bit_width(zigzag_enc(sums[r * width + s + 1])) as usize;
            joint[lx][ly] += 1;
            cx[lx] += 1;
            cy[ly] += 1;
        }
        let mut mi = 0.0;
        for lx in 0..33 {
            if cx[lx] == 0 {
                continue;
            }
            for ly in 0..33 {
                let c = joint[lx][ly];
                if c == 0 {
                    continue;
                }
                let pxy = c as f64 / n;
                let px = cx[lx] as f64 / n;
                let py = cy[ly] as f64 / n;
                mi += pxy * (pxy / (px * py)).log2();
            }
        }
        total_mi += mi;
    }
    total_mi / (width - 1) as f64
}

// ---------------------------------------------------------------------------
// Stack-buffer bit-packing helpers (zero per-block heap resizing)
// ---------------------------------------------------------------------------

/// Pack `values` at fixed `bits` width into `out[pos..]` with branchless 8-byte stores.
#[inline(always)]
fn pack_fixed_into(out: &mut [u8], mut pos: usize, values: &[u32], bits: u32) -> usize {
    if bits == 0 || values.is_empty() {
        return pos;
    }
    let end = pos + (values.len() * bits as usize).div_ceil(8);
    let (mut pending, mut used) = (0u64, 0u32);
    for &value in values {
        pending |= u64::from(value) << used;
        used += bits;
        out[pos..pos + 8].copy_from_slice(&pending.to_le_bytes());
        let whole = used >> 3;
        pos += whole as usize;
        pending >>= whole << 3;
        used &= 7;
    }
    end
}

/// Pack `values` masked by `mask` at fixed `bits` width into `out[pos..]` with branchless 8-byte stores.
#[inline(always)]
fn pack_masked_into(out: &mut [u8], mut pos: usize, values: &[u32], bits: u32) -> usize {
    if bits == 0 || values.is_empty() {
        return pos;
    }
    let mask = if bits == 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    };
    let end = pos + (values.len() * bits as usize).div_ceil(8);
    let (mut pending, mut used) = (0u64, 0u32);
    for &value in values {
        pending |= u64::from(value & mask) << used;
        used += bits;
        out[pos..pos + 8].copy_from_slice(&pending.to_le_bytes());
        let whole = used >> 3;
        pos += whole as usize;
        pending >>= whole << 3;
        used &= 7;
    }
    end
}

#[inline(always)]
fn unpack_fixed_bits(payload: &[u8], out: &mut [u32], bits: u32) -> Result<(), &'static str> {
    if bits == 0 {
        out.fill(0);
        return Ok(());
    }
    let mask = if bits == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << bits) - 1
    };
    let mut words = payload.chunks_exact(4);
    let mut tail = [0u8; 4];
    tail[..words.remainder().len()].copy_from_slice(words.remainder());
    let mut iter = words
        .by_ref()
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .chain(std::iter::once(u32::from_le_bytes(tail)));
    let (mut buf, mut used) = (0u64, 0u32);
    for slot in out.iter_mut() {
        if used < bits {
            let next = iter.next().ok_or("eof in fixed bits")?;
            buf |= u64::from(next) << used;
            used += 32;
        }
        *slot = (buf & mask) as u32;
        buf >>= bits;
        used -= bits;
    }
    if buf != 0 {
        return Err("nonzero trailing bits");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Codec 1: Exact OBPC v2 parameterized by BLOCK_ROWS (256, 128, 64, 32, 16)
// ---------------------------------------------------------------------------

/// Baseline OBPC v2 encoder matching exact `crates/oboro/src/public_bf16_projection/packed.rs` loop.
fn encode_v2_orig(dst: &mut Vec<u8>, sums: &[i32], width: usize) {
    let mut packed = [0u8; 1 + 4 * 128 + 8];
    for block in sums.chunks(128 * width) {
        let rows = block.len() / width;
        for column in 0..width {
            let mut values = [0u32; 128];
            let mut union = 0u32;
            for (value, row) in values.iter_mut().zip(block.chunks_exact(width)) {
                let n = row[column];
                *value = ((n as u32) << 1) ^ ((n >> 31) as u32);
                union |= *value;
            }
            let bits = u32::BITS - union.leading_zeros();
            packed[0] = bits as u8;
            let (mut pending, mut used, mut at) = (0u64, 0u32, 1usize);
            for &value in &values[..if bits == 0 { 0 } else { rows }] {
                pending |= u64::from(value) << used;
                used += bits;
                packed[at..at + 8].copy_from_slice(&pending.to_le_bytes());
                let whole = used / 8;
                at += whole as usize;
                pending >>= 8 * whole;
                used %= 8;
            }
            let end = at + usize::from(used != 0);
            dst.extend_from_slice(&packed[..end]);
        }
    }
}

fn encode_v2<const BLOCK_ROWS: usize>(dst: &mut Vec<u8>, sums: &[i32], width: usize) {
    let mut packed = [0u8; 1 + 4 * 256 + 8];
    for block in sums.chunks(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        for col in 0..width {
            let mut vals = [0u32; BLOCK_ROWS];
            let mut union = 0u32;
            for (v, row) in vals.iter_mut().zip(block.chunks_exact(width)) {
                let z = zigzag_enc(row[col]);
                *v = z;
                union |= z;
            }
            let bits = bit_width(union);
            packed[0] = bits as u8;
            let end = pack_fixed_into(&mut packed, 1, &vals[..rows], bits);
            dst.extend_from_slice(&packed[..end]);
        }
    }
}

fn decode_v2<const BLOCK_ROWS: usize>(
    data: &[u8],
    total_rows: usize,
    width: usize,
) -> Result<Vec<i32>, &'static str> {
    let mut cur = WireCursor::new(data);
    let mut sums = vec![0i32; total_rows * width];
    let mut vals = [0u32; BLOCK_ROWS];
    for block in sums.chunks_mut(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        for col in 0..width {
            let bits = u32::from(cur.read_u8().map_err(|_| "eof")?);
            if bits > 32 {
                return Err("bad width");
            }
            if bits == 0 {
                continue;
            }
            let nbytes = (rows * bits as usize).div_ceil(8);
            let payload = cur.read_exact(nbytes).map_err(|_| "eof")?;
            unpack_fixed_bits(payload, &mut vals[..rows], bits)?;
            let mut union = 0u32;
            for (&v, row) in vals[..rows].iter().zip(block.chunks_exact_mut(width)) {
                union |= v;
                row[col] = zigzag_dec(v);
            }
            if bit_width(union) != bits {
                return Err("nonminimal width");
            }
        }
    }
    if cur.remaining() != 0 {
        return Err("trailing");
    }
    Ok(sums)
}

// ---------------------------------------------------------------------------
// Optimized PFOR & Escaped-Rice building blocks (stack-buffered, O(rows) selection!)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct PforChoice {
    use_bitmap: bool,
    low_bits: u32,
    high_bits: u32,
    exc_count: usize,
    total_bytes: usize,
}

/// O(rows) PFOR parameter selection using precomputed max_val & bit-width histogram.
#[inline]
fn best_pfor_from_hist(
    rows: usize,
    max_val: u32,
    max_bits: u32,
    hist: &[u16; 33],
) -> Option<PforChoice> {
    let raw_bytes = 1 + (rows * max_bits as usize).div_ceil(8);
    let bitmap_bytes = rows.div_ceil(8);

    let mut best: Option<PforChoice> = None;
    let mut best_bytes = raw_bytes;
    let mut exc_count = 0usize;

    // Walk low_bits downward from max_bits - 1 down to 0 so we accumulate exc_count on the fly!
    for low_bits in (0..max_bits).rev() {
        exc_count += usize::from(hist[(low_bits + 1) as usize]);
        if exc_count == 0 {
            continue;
        }
        if exc_count == rows {
            break; // Lower low_bits will still have exc_count == rows.
        }
        let max_high = max_val >> low_bits;
        let high_bits = bit_width(max_high - 1);
        let low_bytes = (rows * low_bits as usize).div_ceil(8);
        let high_bytes = (exc_count * high_bits as usize).div_ceil(8);

        // Bitmap is strictly shorter than (1 byte count + exc_count byte indices) iff exc_count >= bitmap_bytes.
        let use_bitmap = exc_count >= bitmap_bytes;
        let meta_and_pos = if use_bitmap {
            2 + bitmap_bytes
        } else {
            3 + exc_count
        };
        let total_bytes = meta_and_pos + low_bytes + high_bytes;
        if total_bytes < best_bytes {
            best_bytes = total_bytes;
            best = Some(PforChoice {
                use_bitmap,
                low_bits,
                high_bits,
                exc_count,
                total_bytes,
            });
        }
    }
    best
}

#[inline]
fn write_pfor_into<const BLOCK_ROWS: usize>(
    buf: &mut [u8],
    vals: &[u32],
    choice: PforChoice,
) -> usize {
    let rows = vals.len();
    let low_bits = choice.low_bits;
    let mut highs = [0u32; BLOCK_ROWS];
    let mut n_exc = 0usize;

    if choice.use_bitmap {
        buf[0] = (65 + low_bits) as u8;
        buf[1] = choice.high_bits as u8;
        let mut pos = pack_masked_into(buf, 2, vals, low_bits);
        let bmp_len = rows.div_ceil(8);
        let bmp = &mut buf[pos..pos + bmp_len];
        bmp.fill(0);
        for (i, &v) in vals.iter().enumerate() {
            let hi = v >> low_bits;
            if hi != 0 {
                bmp[i >> 3] |= 1u8 << (i & 7);
                highs[n_exc] = hi - 1;
                n_exc += 1;
            }
        }
        pos += bmp_len;
        pack_fixed_into(buf, pos, &highs[..n_exc], choice.high_bits)
    } else {
        buf[0] = (33 + low_bits) as u8;
        buf[1] = choice.exc_count as u8;
        buf[2] = choice.high_bits as u8;
        let mut pos = pack_masked_into(buf, 3, vals, low_bits);
        for (i, &v) in vals.iter().enumerate() {
            let hi = v >> low_bits;
            if hi != 0 {
                buf[pos] = i as u8;
                pos += 1;
                highs[n_exc] = hi - 1;
                n_exc += 1;
            }
        }
        pack_fixed_into(buf, pos, &highs[..n_exc], choice.high_bits)
    }
}

struct SliceCur<'a> {
    buf: &'a [u8],
}

impl<'a> SliceCur<'a> {
    #[inline(always)]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }
    #[inline(always)]
    fn remaining(&self) -> usize {
        self.buf.len()
    }
    #[inline(always)]
    fn as_slice(&self) -> &'a [u8] {
        self.buf
    }
    #[inline(always)]
    fn read_u8(&mut self) -> Result<u8, &'static str> {
        let (&b, rest) = self.buf.split_first().ok_or("eof")?;
        self.buf = rest;
        Ok(b)
    }
    #[inline(always)]
    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        if n > self.buf.len() {
            return Err("eof");
        }
        let (head, tail) = self.buf.split_at(n);
        self.buf = tail;
        Ok(head)
    }
}

#[inline]
fn read_pfor_block<const BLOCK_ROWS: usize>(
    cur: &mut SliceCur<'_>,
    tag: u8,
    rows: usize,
    out: &mut [u32],
) -> Result<(), &'static str> {
    let mut highs = [0u32; BLOCK_ROWS];
    if tag < 65 {
        let low_bits = u32::from(tag - 33);
        let exc_count = usize::from(cur.read_u8()?);
        let high_bits = u32::from(cur.read_u8()?);
        if exc_count == 0 || exc_count >= rows || low_bits + high_bits > 32 {
            return Err("bad pfor index header");
        }
        let low_bytes = (rows * low_bits as usize).div_ceil(8);
        let low_payload = cur.read_exact(low_bytes)?;
        unpack_fixed_bits(low_payload, out, low_bits)?;
        let indices = cur.read_exact(exc_count)?;
        let high_bytes = (exc_count * high_bits as usize).div_ceil(8);
        let high_payload = cur.read_exact(high_bytes)?;
        unpack_fixed_bits(high_payload, &mut highs[..exc_count], high_bits)?;
        let mut prev: Option<u8> = None;
        for (&idx, &hi_m1) in indices.iter().zip(&highs[..exc_count]) {
            if usize::from(idx) >= rows || prev.is_some_and(|p| idx <= p) {
                return Err("non-ascending exception index");
            }
            prev = Some(idx);
            out[usize::from(idx)] |= (hi_m1 + 1) << low_bits;
        }
    } else {
        let low_bits = u32::from(tag - 65);
        let high_bits = u32::from(cur.read_u8()?);
        if low_bits + high_bits > 32 {
            return Err("bad pfor bitmap header");
        }
        let low_bytes = (rows * low_bits as usize).div_ceil(8);
        let low_payload = cur.read_exact(low_bytes)?;
        unpack_fixed_bits(low_payload, out, low_bits)?;
        let bitmap_bytes = rows.div_ceil(8);
        let bitmap = cur.read_exact(bitmap_bytes)?;
        let exc_count: usize = bitmap.iter().map(|b| b.count_ones() as usize).sum();
        let high_bytes = (exc_count * high_bits as usize).div_ceil(8);
        let high_payload = cur.read_exact(high_bytes)?;
        unpack_fixed_bits(high_payload, &mut highs[..exc_count], high_bits)?;
        let mut k = 0usize;
        for (byte_i, &b) in bitmap.iter().enumerate() {
            let mut m = b;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                let row = byte_i * 8 + tz;
                if row >= rows {
                    return Err("nonzero unused bitmap bit");
                }
                out[row] |= (highs[k] + 1) << low_bits;
                k += 1;
                m &= m - 1;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Fast Split-Stream Escaped Rice (Q_ESC = 8, deterministic 2-candidate k!)
// ---------------------------------------------------------------------------

const RICE_Q_ESC: u32 = 8;

#[derive(Clone, Copy)]
struct RiceChoice {
    k: u32,
    esc_bits: u32,
    total_bytes: usize,
}

#[inline]
fn eval_escaped_rice(vals: &[u32], k: u32) -> RiceChoice {
    let rows = vals.len();
    let mut unary_bits = 0usize;
    let mut esc_count = 0usize;
    let mut max_esc = 0u32;
    for &v in vals {
        let q = v >> k;
        if q < RICE_Q_ESC {
            unary_bits += (q + 1) as usize;
        } else {
            unary_bits += RICE_Q_ESC as usize;
            esc_count += 1;
            max_esc = max_esc.max(q - RICE_Q_ESC);
        }
    }
    let low_bytes = (rows * k as usize).div_ceil(8);
    let unary_bytes = unary_bits.div_ceil(8);
    let (esc_bits, esc_bytes) = if esc_count == 0 {
        (0, 0)
    } else {
        let eb = bit_width(max_esc);
        (eb, 1 + (esc_count * eb as usize).div_ceil(8))
    };
    RiceChoice {
        k,
        esc_bits,
        total_bytes: 1 + low_bytes + unary_bytes + esc_bytes,
    }
}

#[inline(always)]
fn eval_escaped_rice_pair(
    vals: &[u32],
    k0: u32,
    max_bits: u32,
    budget_bytes: usize,
) -> Option<RiceChoice> {
    let rows = vals.len();
    let k1 = (k0 + 1).min(max_bits.saturating_sub(1));
    if k1 == k0 {
        let c = eval_escaped_rice(vals, k0);
        return (c.total_bytes < budget_bytes).then_some(c);
    }
    let (mut ub0, mut ec0, mut me0) = (0u32, 0u32, 0u32);
    let (mut ub1, mut ec1, mut me1) = (0u32, 0u32, 0u32);
    // Branchless accumulation: bit_width(bitwise OR of excesses) == bit_width(max excess)!
    for &v in vals {
        let q0 = v >> k0;
        let in0 = q0 < RICE_Q_ESC;
        ub0 += if in0 { q0 + 1 } else { RICE_Q_ESC };
        ec0 += u32::from(!in0);
        me0 |= q0.saturating_sub(RICE_Q_ESC);

        let q1 = q0 >> 1;
        let in1 = q1 < RICE_Q_ESC;
        ub1 += if in1 { q1 + 1 } else { RICE_Q_ESC };
        ec1 += u32::from(!in1);
        me1 |= q1.saturating_sub(RICE_Q_ESC);
    }
    let finish = |k: u32, ub: u32, ec: u32, me: u32| {
        let low_bytes = (rows * k as usize).div_ceil(8);
        let unary_bytes = (ub as usize).div_ceil(8);
        let (eb, esc_bytes) = if ec == 0 {
            (0, 0)
        } else {
            let eb = bit_width(me);
            (eb, 1 + (ec as usize * eb as usize).div_ceil(8))
        };
        RiceChoice {
            k,
            esc_bits: eb,
            total_bytes: 1 + low_bytes + unary_bytes + esc_bytes,
        }
    };
    let c0 = finish(k0, ub0, ec0, me0);
    let c1 = finish(k1, ub1, ec1, me1);
    let best = if c1.total_bytes < c0.total_bytes {
        c1
    } else {
        c0
    };
    (best.total_bytes < budget_bytes).then_some(best)
}

/// Deterministic O(rows) Escaped-Rice parameter selector testing only `CANDS` values near `k_est`!
/// `k_est` is computed solely from `sum(vals)` and `max_bits`.
#[inline]
fn best_escaped_rice_fast<const CANDS: usize>(
    vals: &[u32],
    sum: u64,
    max_bits: u32,
    budget_bytes: usize,
) -> Option<RiceChoice> {
    let rows = vals.len();
    let mean = (sum / rows as u64) as u32;
    // Optimal Rice parameter for Half-Normal/Geometric: 2^k ~ mean * ln(2) ~ mean * 177/256.
    // bit_width(x) = floor(log2(x)) + 1, so subtract 1 for floor(log2(mean * ln(2))).
    let k0 = bit_width((u64::from(mean) * 177 / 256) as u32)
        .saturating_sub(1)
        .min(max_bits.saturating_sub(1));

    if CANDS == 2 {
        return eval_escaped_rice_pair(vals, k0, max_bits, budget_bytes);
    }

    let (lo, hi) = if CANDS == 1 {
        (k0, k0)
    } else {
        (
            k0.saturating_sub(1),
            (k0 + 2).min(max_bits.saturating_sub(1)),
        )
    };
    let mut best: Option<RiceChoice> = None;
    let mut best_bytes = budget_bytes;
    for k in lo..=hi {
        let c = eval_escaped_rice(vals, k);
        if c.total_bytes < best_bytes {
            best_bytes = c.total_bytes;
            best = Some(c);
        }
    }
    best
}

#[inline]
fn write_escaped_rice_into<const BLOCK_ROWS: usize>(
    buf: &mut [u8],
    vals: &[u32],
    choice: RiceChoice,
) -> usize {
    let k = choice.k;
    buf[0] = (97 + k) as u8;
    let mut pos = pack_masked_into(buf, 1, vals, k);

    let mut escs = [0u32; BLOCK_ROWS];
    let mut n_esc = 0usize;
    let mut pending = 0u64;
    let mut used = 0u32;
    for &v in vals {
        let q = v >> k;
        if q < RICE_Q_ESC {
            pending |= 1u64 << (used + q);
            used += q + 1;
        } else {
            used += RICE_Q_ESC;
            escs[n_esc] = q - RICE_Q_ESC;
            n_esc += 1;
        }
        if used >= 32 {
            buf[pos..pos + 4].copy_from_slice(&(pending as u32).to_le_bytes());
            pos += 4;
            pending >>= 32;
            used -= 32;
        }
    }
    while used >= 8 {
        buf[pos] = pending as u8;
        pos += 1;
        pending >>= 8;
        used -= 8;
    }
    if used > 0 {
        buf[pos] = pending as u8;
        pos += 1;
    }
    if n_esc > 0 {
        buf[pos] = choice.esc_bits as u8;
        pos += 1;
        pos = pack_fixed_into(buf, pos, &escs[..n_esc], choice.esc_bits);
    }
    pos
}

/// Fast Escaped-Rice decoder: refills 32 bits at a time from the remaining slice and
/// advances the cursor by exact consumed unary bytes (strictly rejecting nonzero trailing bits).
#[inline]
fn read_escaped_rice_block<const BLOCK_ROWS: usize>(
    cur: &mut SliceCur<'_>,
    tag: u8,
    rows: usize,
    out: &mut [u32],
) -> Result<(), &'static str> {
    let k = u32::from(tag - 97);
    if k > 31 {
        return Err("bad rice k");
    }
    if k > 0 {
        let low_bytes = (rows * k as usize).div_ceil(8);
        let low_payload = cur.read_exact(low_bytes)?;
        unpack_fixed_bits(low_payload, out, k)?;
    } else {
        out.fill(0);
    }

    let rem = cur.as_slice();
    let mut esc_pos = [0u8; BLOCK_ROWS];
    let mut n_esc = 0usize;
    let mut buf = 0u64;
    let mut avail = 0u32;
    let mut byte_pos = 0usize;
    let mut bits_consumed = 0usize;

    for (i, slot) in out.iter_mut().enumerate().take(rows) {
        if avail < RICE_Q_ESC {
            if byte_pos + 4 <= rem.len() {
                let w = u32::from_le_bytes([
                    rem[byte_pos],
                    rem[byte_pos + 1],
                    rem[byte_pos + 2],
                    rem[byte_pos + 3],
                ]);
                buf |= u64::from(w) << avail;
                avail += 32;
                byte_pos += 4;
            } else {
                while avail < RICE_Q_ESC && byte_pos < rem.len() {
                    buf |= u64::from(rem[byte_pos]) << avail;
                    avail += 8;
                    byte_pos += 1;
                }
            }
        }
        let tz = buf.trailing_zeros();
        if tz >= RICE_Q_ESC {
            if avail < RICE_Q_ESC {
                return Err("eof in rice unary");
            }
            buf >>= RICE_Q_ESC;
            avail -= RICE_Q_ESC;
            bits_consumed += RICE_Q_ESC as usize;
            esc_pos[n_esc] = i as u8;
            n_esc += 1;
        } else {
            let need = tz + 1;
            if avail < need {
                return Err("eof in rice unary");
            }
            *slot |= tz << k;
            buf >>= need;
            avail -= need;
            bits_consumed += need as usize;
        }
    }
    let unary_bytes = bits_consumed.div_ceil(8);
    let pad_bits = bits_consumed & 7;
    if pad_bits != 0 && (rem[unary_bytes - 1] >> pad_bits) != 0 {
        return Err("nonzero rice padding");
    }
    cur.read_exact(unary_bytes)?;

    if n_esc > 0 {
        let esc_bits = u32::from(cur.read_u8()?);
        if esc_bits > 32 {
            return Err("bad rice esc_bits");
        }
        let mut escs = [0u32; BLOCK_ROWS];
        let esc_bytes = (n_esc * esc_bits as usize).div_ceil(8);
        let esc_payload = cur.read_exact(esc_bytes)?;
        unpack_fixed_bits(esc_payload, &mut escs[..n_esc], esc_bits)?;
        for (&pos, &e) in esc_pos[..n_esc].iter().zip(&escs[..n_esc]) {
            let q = e + RICE_Q_ESC;
            out[usize::from(pos)] |= q << k;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Optimized PFOR-only and Hybrid (PFOR + Escaped-Rice) codecs
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct ModeStats {
    zero: usize,
    raw: usize,
    pfor_idx: usize,
    pfor_bmp: usize,
    erice: usize,
}

/// Build 33-bin bit-width histogram with 2-way accumulation to avoid x86 STL forwarding stalls.
#[inline(always)]
fn stats_and_hist(vals: &[u32]) -> (u32, u64, [u16; 33]) {
    let mut h0 = [0u16; 33];
    let mut h1 = [0u16; 33];
    let mut max0 = 0u32;
    let mut max1 = 0u32;
    let mut sum0 = 0u64;
    let mut sum1 = 0u64;
    let mut chunks = vals.chunks_exact(2);
    for pair in &mut chunks {
        let a = pair[0];
        let b = pair[1];
        max0 = max0.max(a);
        max1 = max1.max(b);
        sum0 += u64::from(a);
        sum1 += u64::from(b);
        h0[bit_width(a) as usize] += 1;
        h1[bit_width(b) as usize] += 1;
    }
    for &a in chunks.remainder() {
        max0 = max0.max(a);
        sum0 += u64::from(a);
        h0[bit_width(a) as usize] += 1;
    }
    for i in 0..33 {
        h0[i] += h1[i];
    }
    (max0.max(max1), sum0 + sum1, h0)
}

/// Fused column extract + zigzag + max/sum/histogram in a single pass over `block`.
#[inline(always)]
fn extract_col_and_stats(
    block: &[i32],
    width: usize,
    col: usize,
    vals: &mut [u32],
) -> (u32, u64, [u16; 33]) {
    let mut h0 = [0u16; 33];
    let mut h1 = [0u16; 33];
    let mut max0 = 0u32;
    let mut max1 = 0u32;
    let mut sum0 = 0u64;
    let mut sum1 = 0u64;
    let rows = vals.len();
    let mut r = 0usize;
    let mut idx = col;
    while r + 1 < rows {
        let a = zigzag_enc(block[idx]);
        let b = zigzag_enc(block[idx + width]);
        vals[r] = a;
        vals[r + 1] = b;
        max0 = max0.max(a);
        max1 = max1.max(b);
        sum0 += u64::from(a);
        sum1 += u64::from(b);
        h0[bit_width(a) as usize] += 1;
        h1[bit_width(b) as usize] += 1;
        r += 2;
        idx += 2 * width;
    }
    if r < rows {
        let a = zigzag_enc(block[idx]);
        vals[r] = a;
        max0 = max0.max(a);
        sum0 += u64::from(a);
        h0[bit_width(a) as usize] += 1;
    }
    for i in 0..33 {
        h0[i] += h1[i];
    }
    (max0.max(max1), sum0 + sum1, h0)
}

fn encode_pfor_fast<const BLOCK_ROWS: usize>(dst: &mut Vec<u8>, sums: &[i32], width: usize) {
    let mut packed = [0u8; 4 * 256 + 64];
    for block in sums.chunks(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        for col in 0..width {
            let mut vals = [0u32; BLOCK_ROWS];
            let (max_val, _, hist) = extract_col_and_stats(block, width, col, &mut vals[..rows]);
            let max_bits = bit_width(max_val);
            if max_bits == 0 {
                dst.push(0);
                continue;
            }
            let end = if let Some(choice) = best_pfor_from_hist(rows, max_val, max_bits, &hist) {
                write_pfor_into::<BLOCK_ROWS>(&mut packed, &vals[..rows], choice)
            } else {
                packed[0] = max_bits as u8;
                pack_fixed_into(&mut packed, 1, &vals[..rows], max_bits)
            };
            dst.extend_from_slice(&packed[..end]);
        }
    }
}

fn encode_hybrid_fast<const BLOCK_ROWS: usize, const RICE_CANDS: usize>(
    dst: &mut Vec<u8>,
    sums: &[i32],
    width: usize,
    mut stats: Option<&mut ModeStats>,
) {
    let mut packed = [0u8; 4 * 256 + 64];
    for block in sums.chunks(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        for col in 0..width {
            let mut vals = [0u32; BLOCK_ROWS];
            let (max_val, sum, hist) = extract_col_and_stats(block, width, col, &mut vals[..rows]);
            let max_bits = bit_width(max_val);
            if max_bits == 0 {
                dst.push(0);
                if let Some(st) = stats.as_deref_mut() {
                    st.zero += 1;
                }
                continue;
            }
            let raw_bytes = 1 + (rows * max_bits as usize).div_ceil(8);
            let pfor = best_pfor_from_hist(rows, max_val, max_bits, &hist);
            let pfor_budget = pfor.map_or(raw_bytes, |c| c.total_bytes);
            let rice =
                best_escaped_rice_fast::<RICE_CANDS>(&vals[..rows], sum, max_bits, pfor_budget);

            let end = if let Some(rc) = rice {
                if let Some(st) = stats.as_deref_mut() {
                    st.erice += 1;
                }
                write_escaped_rice_into::<BLOCK_ROWS>(&mut packed, &vals[..rows], rc)
            } else if let Some(pc) = pfor {
                if let Some(st) = stats.as_deref_mut() {
                    if pc.use_bitmap {
                        st.pfor_bmp += 1;
                    } else {
                        st.pfor_idx += 1;
                    }
                }
                write_pfor_into::<BLOCK_ROWS>(&mut packed, &vals[..rows], pc)
            } else {
                if let Some(st) = stats.as_deref_mut() {
                    st.raw += 1;
                }
                packed[0] = max_bits as u8;
                pack_fixed_into(&mut packed, 1, &vals[..rows], max_bits)
            };
            dst.extend_from_slice(&packed[..end]);
        }
    }
}

/// Strict canonical decoder: verifies every block used the unique deterministic optimal mode/tag!
fn decode_hybrid_canonical<const BLOCK_ROWS: usize>(
    data: &[u8],
    total_rows: usize,
    width: usize,
) -> Result<Vec<i32>, &'static str> {
    let mut cur = SliceCur::new(data);
    let mut sums = vec![0i32; total_rows * width];
    let mut vals = [0u32; BLOCK_ROWS];
    for block in sums.chunks_mut(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        for col in 0..width {
            let tag = cur.read_u8()?;
            if tag == 0 {
                continue;
            } else if tag <= 32 {
                let bits = u32::from(tag);
                let payload = cur.read_exact((rows * bits as usize).div_ceil(8))?;
                unpack_fixed_bits(payload, &mut vals[..rows], bits)?;
            } else if tag <= 96 {
                read_pfor_block::<BLOCK_ROWS>(&mut cur, tag, rows, &mut vals[..rows])?;
            } else if tag <= 128 {
                read_escaped_rice_block::<BLOCK_ROWS>(&mut cur, tag, rows, &mut vals[..rows])?;
            } else {
                return Err("bad hybrid tag");
            }
            // Enforce strict canonical mode selection!
            let (max_val, sum, hist) = stats_and_hist(&vals[..rows]);
            let max_bits = bit_width(max_val);
            if max_bits == 0 {
                return Err("noncanonical zero block");
            }
            let raw_bytes = 1 + (rows * max_bits as usize).div_ceil(8);
            let pfor = best_pfor_from_hist(rows, max_val, max_bits, &hist);
            let pfor_budget = pfor.map_or(raw_bytes, |c| c.total_bytes);
            let rice = best_escaped_rice_fast::<2>(&vals[..rows], sum, max_bits, pfor_budget);
            let expected_tag = if let Some(rc) = rice {
                (97 + rc.k) as u8
            } else if let Some(pc) = pfor {
                if pc.use_bitmap {
                    (65 + pc.low_bits) as u8
                } else {
                    (33 + pc.low_bits) as u8
                }
            } else {
                max_bits as u8
            };
            if tag != expected_tag {
                return Err("noncanonical block mode");
            }
            for (&v, row) in vals[..rows].iter().zip(block.chunks_exact_mut(width)) {
                row[col] = zigzag_dec(v);
            }
        }
    }
    if cur.remaining() != 0 {
        return Err("trailing");
    }
    Ok(sums)
}

fn decode_hybrid_fast<const BLOCK_ROWS: usize>(
    data: &[u8],
    total_rows: usize,
    width: usize,
) -> Result<Vec<i32>, &'static str> {
    let mut cur = SliceCur::new(data);
    let mut sums = vec![0i32; total_rows * width];
    let mut vals = [0u32; BLOCK_ROWS];
    for block in sums.chunks_mut(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        for col in 0..width {
            let tag = cur.read_u8()?;
            if tag == 0 {
                continue;
            } else if tag <= 32 {
                let bits = u32::from(tag);
                let payload = cur.read_exact((rows * bits as usize).div_ceil(8))?;
                unpack_fixed_bits(payload, &mut vals[..rows], bits)?;
            } else if tag <= 96 {
                read_pfor_block::<BLOCK_ROWS>(&mut cur, tag, rows, &mut vals[..rows])?;
            } else if tag <= 128 {
                read_escaped_rice_block::<BLOCK_ROWS>(&mut cur, tag, rows, &mut vals[..rows])?;
            } else {
                return Err("bad hybrid tag");
            }
            for (&v, row) in vals[..rows].iter().zip(block.chunks_exact_mut(width)) {
                row[col] = zigzag_dec(v);
            }
        }
    }
    if cur.remaining() != 0 {
        return Err("trailing");
    }
    Ok(sums)
}

// ---------------------------------------------------------------------------
// Whole-Column 4-Way Interleaved rANS on (L, top_bit) buckets + raw extra bits
// ---------------------------------------------------------------------------

const RANS_BITS: u32 = 12;
const RANS_M: u32 = 1 << RANS_BITS;
const RANS_L: u32 = 1 << 23;

fn quantize_freqs(counts: &[usize], freqs: &mut [u16]) {
    let total: usize = counts.iter().sum();
    debug_assert!(total > 0);
    let mut sum = 0u32;
    let mut max_i = 0usize;
    let mut max_f = 0u16;
    for (i, &c) in counts.iter().enumerate() {
        if c == 0 {
            freqs[i] = 0;
        } else {
            let f =
                ((c as u64 * u64::from(RANS_M) + (total as u64 / 2)) / total as u64).max(1) as u16;
            freqs[i] = f;
            sum += u32::from(f);
            if f > max_f {
                max_f = f;
                max_i = i;
            }
        }
    }
    while sum > RANS_M {
        let mut best = max_i;
        let mut best_f = 0u16;
        for (i, &f) in freqs.iter().enumerate() {
            if f > best_f && f > 1 {
                best_f = f;
                best = i;
            }
        }
        let drop = ((sum - RANS_M).min(u32::from(freqs[best] - 1))) as u16;
        freqs[best] -= drop;
        sum -= u32::from(drop);
    }
    while sum < RANS_M {
        let add = (RANS_M - sum) as u16;
        freqs[max_i] += add;
        sum += u32::from(add);
    }
}

fn encode_col_rans_msb2(dst: &mut Vec<u8>, sums: &[i32], rows: usize, width: usize) {
    let mut syms = vec![0u8; rows];
    let mut extras = vec![0u32; rows];
    let mut extra_lens = vec![0u8; rows];
    let mut rans_buf = Vec::with_capacity(rows);

    for col in 0..width {
        let mut counts = [0usize; 64];
        let mut union = 0u32;
        for r in 0..rows {
            let z = zigzag_enc(sums[r * width + col]);
            union |= z;
            let (sym, elen) = msb2_split(z);
            syms[r] = sym as u8;
            extra_lens[r] = elen as u8;
            extras[r] = if elen == 0 {
                0
            } else {
                z & ((1u32 << elen) - 1)
            };
            counts[sym] += 1;
        }
        if union == 0 {
            dst.push(0);
            continue;
        }
        let min_sym = counts.iter().position(|&c| c > 0).unwrap();
        let max_sym = counts.iter().rposition(|&c| c > 0).unwrap();
        let span = max_sym - min_sym + 1;
        let mut freqs = [0u16; 64];
        quantize_freqs(&counts[min_sym..=max_sym], &mut freqs[..span]);
        let mut cum = [0u16; 65];
        for i in 0..span {
            cum[i + 1] = cum[i] + freqs[i];
        }

        dst.push(1);
        dst.push(min_sym as u8);
        dst.push(span as u8);
        for &f in &freqs[..span] {
            if f < 128 {
                dst.push(f as u8);
            } else {
                dst.push(0x80 | ((f >> 8) as u8));
                dst.push((f & 0xff) as u8);
            }
        }

        rans_buf.clear();
        let mut states = [RANS_L; 4];
        for r in (0..rows).rev() {
            let lane = r & 3;
            let s = usize::from(syms[r]) - min_sym;
            let f = u32::from(freqs[s]);
            let c = u32::from(cum[s]);
            let mut x = states[lane];
            let x_max = ((RANS_L >> RANS_BITS) << 8) * f;
            while x >= x_max {
                rans_buf.push((x & 0xff) as u8);
                x >>= 8;
            }
            states[lane] = ((x / f) << RANS_BITS) + (x % f) + c;
        }
        let rans_len_pos = dst.len();
        dst.extend_from_slice(&0u32.to_le_bytes());
        for &st in &states {
            dst.extend_from_slice(&st.to_le_bytes());
        }
        let rstart = dst.len();
        dst.extend(rans_buf.iter().rev().copied());
        let rlen = (dst.len() - rstart) as u32;
        dst[rans_len_pos..rans_len_pos + 4].copy_from_slice(&rlen.to_le_bytes());

        let mut pending = 0u64;
        let mut used = 0u32;
        for r in 0..rows {
            let elen = u32::from(extra_lens[r]);
            if elen > 0 {
                pending |= u64::from(extras[r]) << used;
                used += elen;
                while used >= 8 {
                    dst.push(pending as u8);
                    pending >>= 8;
                    used -= 8;
                }
            }
        }
        if used > 0 {
            dst.push(pending as u8);
        }
    }
}

fn decode_col_rans_msb2(data: &[u8], rows: usize, width: usize) -> Result<Vec<i32>, &'static str> {
    let mut cur = WireCursor::new(data);
    let mut sums = vec![0i32; rows * width];
    let mut sym_lut = [0u8; RANS_M as usize];
    let mut syms = vec![0u8; rows];

    let mut base_lut = [0u32; 64];
    let mut extra_lut = [0u8; 64];
    for sym in 0..64usize {
        if sym < 4 {
            base_lut[sym] = sym as u32;
            extra_lut[sym] = 0;
        } else {
            let l = (sym + 2) / 2;
            let top = (sym + 2) & 1;
            base_lut[sym] = ((2 | top) as u32) << (l - 2);
            extra_lut[sym] = (l - 2) as u8;
        }
    }

    for col in 0..width {
        let mode = cur.read_u8().map_err(|_| "eof")?;
        if mode == 0 {
            continue;
        }
        if mode != 1 {
            return Err("bad rans mode");
        }
        let min_sym = usize::from(cur.read_u8().map_err(|_| "eof")?);
        let span = usize::from(cur.read_u8().map_err(|_| "eof")?);
        if span == 0 || min_sym + span > 64 {
            return Err("bad rans span");
        }
        let mut freqs = [0u16; 64];
        let mut cum = [0u16; 65];
        for i in 0..span {
            let b0 = cur.read_u8().map_err(|_| "eof")?;
            let f = if (b0 & 0x80) == 0 {
                u16::from(b0)
            } else {
                let b1 = cur.read_u8().map_err(|_| "eof")?;
                (u16::from(b0 & 0x7f) << 8) | u16::from(b1)
            };
            freqs[i] = f;
            cum[i + 1] = cum[i] + f;
        }
        if u32::from(cum[span]) != RANS_M {
            return Err("bad rans table sum");
        }
        for i in 0..span {
            sym_lut[usize::from(cum[i])..usize::from(cum[i + 1])].fill((min_sym + i) as u8);
        }

        let rlen = cur.read_u32().map_err(|_| "eof")? as usize;
        let mut states = [0u32; 4];
        for st in &mut states {
            *st = cur.read_u32().map_err(|_| "eof")?;
        }
        let rbytes = cur.read_exact(rlen).map_err(|_| "eof")?;
        let mut rpos = 0usize;

        let mut total_extra_bits = 0usize;
        for (r, sym_slot) in syms.iter_mut().enumerate().take(rows) {
            let lane = r & 3;
            let x = states[lane];
            let slot = (x & (RANS_M - 1)) as usize;
            let sym = sym_lut[slot];
            let s = usize::from(sym) - min_sym;
            let f = u32::from(freqs[s]);
            let c = u32::from(cum[s]);
            let mut next = f * (x >> RANS_BITS) + (slot as u32) - c;
            while next < RANS_L {
                if rpos >= rbytes.len() {
                    return Err("rans underflow");
                }
                next = (next << 8) | u32::from(rbytes[rpos]);
                rpos += 1;
            }
            states[lane] = next;
            *sym_slot = sym;
            total_extra_bits += usize::from(extra_lut[usize::from(sym)]);
        }
        if rpos != rbytes.len() || states != [RANS_L; 4] {
            return Err("noncanonical rans final state");
        }

        let extra_bytes = total_extra_bits.div_ceil(8);
        let eb = cur.read_exact(extra_bytes).map_err(|_| "eof")?;
        let mut epos = 0usize;
        let mut buf = 0u64;
        let mut avail = 0u32;
        for (r, &sym) in syms.iter().enumerate() {
            let elen = u32::from(extra_lut[usize::from(sym)]);
            while avail < elen {
                buf |= u64::from(eb[epos]) << avail;
                epos += 1;
                avail += 8;
            }
            let extra = if elen == 0 {
                0
            } else {
                let m = (1u64 << elen) - 1;
                let v = (buf & m) as u32;
                buf >>= elen;
                avail -= elen;
                v
            };
            sums[r * width + col] = zigzag_dec(base_lut[usize::from(sym)] | extra);
        }
        if buf != 0 {
            return Err("nonzero extra padding");
        }
    }
    if cur.remaining() != 0 {
        return Err("trailing");
    }
    Ok(sums)
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Dataset {
    name: &'static str,
    role_weight_in_llama8b: f64,
    rows: usize,
    k: usize,
    dw: usize,
    dx: usize,
    width: usize,
    sums: Vec<i32>,
}

type EncodeFn = fn(&mut Vec<u8>, &[i32], usize, usize);
type DecodeFn = fn(&[u8], usize, usize) -> Result<Vec<i32>, &'static str>;

struct Codec {
    name: &'static str,
    encode: EncodeFn,
    decode: DecodeFn,
}

fn main() {
    let emit_json = std::env::args().any(|a| a == "--json");
    let fixture_dir = Path::new("docs/measurements/llama31-8b-layer0-q");
    let real_input = load_bf16_file(&fixture_dir.join("input.bf16"));
    let real_rmsnorm = load_bf16_file(&fixture_dir.join("served-rmsnorm.bf16"));
    let real_q_out = load_bf16_file(&fixture_dir.join("served-default.bf16"));

    let mut rng = Rng::new(0x0b07_0b0c_2026_0001);
    let mut datasets = Vec::new();

    {
        let w = gen_weights(&mut rng, 2048, 4096, 0.02, false);
        let (dw, dx, width, sums) = compute_diagonals(&w, &real_input, 2048);
        datasets.push(Dataset {
            name: "RealL0-Q-GaussW",
            role_weight_in_llama8b: 0.0,
            rows: 2048,
            k: 4096,
            dw,
            dx,
            width,
            sums,
        });
    }
    {
        let w = gen_weights(&mut rng, 2048, 4096, 0.02, true);
        let (dw, dx, width, sums) = compute_diagonals(&w, &real_input, 2048);
        datasets.push(Dataset {
            name: "RealL0-Q-HeavyW",
            role_weight_in_llama8b: 0.0871,
            rows: 2048,
            k: 4096,
            dw,
            dx,
            width,
            sums,
        });
    }
    {
        let w = gen_weights(&mut rng, 1024, 4096, 0.02, true);
        let (dw, dx, width, sums) = compute_diagonals(&w, &real_rmsnorm, 1024);
        datasets.push(Dataset {
            name: "RealL0-KV-HeavyW",
            role_weight_in_llama8b: 0.0436,
            rows: 1024,
            k: 4096,
            dw,
            dx,
            width,
            sums,
        });
    }
    {
        let x = gen_activation(&mut rng, 4096, 0.08, 0.004, 10.0, 0.0);
        let w = gen_weights(&mut rng, 2048, 4096, 0.018, true);
        let (dw, dx, width, sums) = compute_diagonals(&w, &x, 2048);
        datasets.push(Dataset {
            name: "Llama-O-proj",
            role_weight_in_llama8b: 0.0871,
            rows: 2048,
            k: 4096,
            dw,
            dx,
            width,
            sums,
        });
    }
    {
        let w = gen_weights(&mut rng, 4096, 4096, 0.018, true);
        let (dw, dx, width, sums) = compute_diagonals(&w, &real_rmsnorm, 4096);
        datasets.push(Dataset {
            name: "RealL0-GateUp",
            role_weight_in_llama8b: 0.6098,
            rows: 4096,
            k: 4096,
            dw,
            dx,
            width,
            sums,
        });
    }
    {
        let x = gen_activation(&mut rng, 14336, 0.15, 0.01, 18.0, 0.02);
        let w = gen_weights(&mut rng, 1024, 14336, 0.014, true);
        let (dw, dx, width, sums) = compute_diagonals(&w, &x, 1024);
        datasets.push(Dataset {
            name: "Llama-Down-14k",
            role_weight_in_llama8b: 0.0871,
            rows: 1024,
            k: 14336,
            dw,
            dx,
            width,
            sums,
        });
    }
    {
        let w = gen_weights(&mut rng, 2048, 4096, 0.025, true);
        let (dw, dx, width, sums) = compute_diagonals(&w, &real_q_out, 2048);
        datasets.push(Dataset {
            name: "RealL0-Head",
            role_weight_in_llama8b: 0.0853,
            rows: 2048,
            k: 4096,
            dw,
            dx,
            width,
            sums,
        });
    }

    let codecs: &[Codec] = &[
        Codec {
            name: "v2_blk128",
            encode: |d, s, _, w| encode_v2_orig(d, s, w),
            decode: decode_v2::<128>,
        },
        Codec {
            name: "v2_blk256",
            encode: |d, s, _, w| encode_v2::<256>(d, s, w),
            decode: decode_v2::<256>,
        },
        Codec {
            name: "v2_blk64",
            encode: |d, s, _, w| encode_v2::<64>(d, s, w),
            decode: decode_v2::<64>,
        },
        Codec {
            name: "v2_blk32",
            encode: |d, s, _, w| encode_v2::<32>(d, s, w),
            decode: decode_v2::<32>,
        },
        Codec {
            name: "pfor_blk128_fast",
            encode: |d, s, _, w| encode_pfor_fast::<128>(d, s, w),
            decode: decode_hybrid_fast::<128>,
        },
        Codec {
            name: "pfor_blk256_fast",
            encode: |d, s, _, w| encode_pfor_fast::<256>(d, s, w),
            decode: decode_hybrid_fast::<256>,
        },
        Codec {
            name: "hybrid_128_r1",
            encode: |d, s, _, w| encode_hybrid_fast::<128, 1>(d, s, w, None),
            decode: decode_hybrid_fast::<128>,
        },
        Codec {
            name: "hybrid_128_r2",
            encode: |d, s, _, w| encode_hybrid_fast::<128, 2>(d, s, w, None),
            decode: decode_hybrid_fast::<128>,
        },
        Codec {
            name: "hybrid_128_r4",
            encode: |d, s, _, w| encode_hybrid_fast::<128, 4>(d, s, w, None),
            decode: decode_hybrid_fast::<128>,
        },
        Codec {
            name: "hybrid_256_r2",
            encode: |d, s, _, w| encode_hybrid_fast::<256, 2>(d, s, w, None),
            decode: decode_hybrid_fast::<256>,
        },
        Codec {
            name: "hybrid_256_r2_canon",
            encode: |d, s, _, w| encode_hybrid_fast::<256, 2>(d, s, w, None),
            decode: decode_hybrid_canonical::<256>,
        },
        Codec {
            name: "col_rans_msb2",
            encode: |d, s, r, w| encode_col_rans_msb2(d, s, r, w),
            decode: decode_col_rans_msb2,
        },
    ];

    let mut v2_sizes = Vec::new();
    let mut total_raw_bytes = 0usize;
    let mut total_words = 0usize;
    let mut total_h_msb2_bits = 0.0f64;
    for ds in &datasets {
        let mut b = Vec::new();
        encode_v2::<128>(&mut b, &ds.sums, ds.width);
        v2_sizes.push(b.len());
        total_raw_bytes += ds.sums.len() * 4;
        total_words += ds.sums.len();
        for s in 0..ds.width {
            let col: Vec<u32> = (0..ds.rows)
                .map(|r| zigzag_enc(ds.sums[r * ds.width + s]))
                .collect();
            total_h_msb2_bits += msb2_model_entropy(&col) * ds.rows as f64;
        }
    }
    let total_v2_bytes: usize = v2_sizes.iter().sum();

    // Measure mode distribution for hybrid_128_r2 and hybrid_256_r2
    let mut st128 = ModeStats::default();
    let mut st256 = ModeStats::default();
    for ds in &datasets {
        let mut b = Vec::new();
        encode_hybrid_fast::<128, 2>(&mut b, &ds.sums, ds.width, Some(&mut st128));
        b.clear();
        encode_hybrid_fast::<256, 2>(&mut b, &ds.sums, ds.width, Some(&mut st256));
    }

    let reps = 21usize;
    let mut v2_enc_ms = 0.0f64;
    let mut v2_dec_ms = 0.0f64;

    struct CodecResult {
        name: &'static str,
        total_bytes: usize,
        bpw: f64,
        pct_vs_v2: f64,
        llama_pct: f64,
        enc_mbs: f64,
        dec_mbs: f64,
        enc_ratio: f64,
        dec_ratio: f64,
    }
    let mut results = Vec::new();

    for (ci, codec) in codecs.iter().enumerate() {
        let mut total_bytes = 0usize;
        let mut weighted_num = 0.0f64;
        let mut weighted_den = 0.0f64;
        let mut encoded_per_ds = Vec::with_capacity(datasets.len());

        for (di, ds) in datasets.iter().enumerate() {
            let mut buf = Vec::with_capacity(v2_sizes[di]);
            (codec.encode)(&mut buf, &ds.sums, ds.rows, ds.width);
            let decoded = (codec.decode)(&buf, ds.rows, ds.width)
                .unwrap_or_else(|e| panic!("{} failed decode on {}: {e}", codec.name, ds.name));
            assert_eq!(
                decoded, ds.sums,
                "{} round-trip mismatch on {}",
                codec.name, ds.name
            );
            total_bytes += buf.len();
            if ds.role_weight_in_llama8b > 0.0 {
                let b_per_row = buf.len() as f64 / ds.rows as f64;
                let v2_per_row = v2_sizes[di] as f64 / ds.rows as f64;
                weighted_num += ds.role_weight_in_llama8b * b_per_row;
                weighted_den += ds.role_weight_in_llama8b * v2_per_row;
            }
            encoded_per_ds.push(buf);
        }

        let mut enc_best_ns = u128::MAX;
        let mut scratch = Vec::with_capacity(total_v2_bytes);
        for _ in 0..reps {
            let t0 = Instant::now();
            for ds in &datasets {
                scratch.clear();
                (codec.encode)(&mut scratch, &ds.sums, ds.rows, ds.width);
            }
            enc_best_ns = enc_best_ns.min(t0.elapsed().as_nanos());
        }

        let mut dec_best_ns = u128::MAX;
        for _ in 0..reps {
            let t0 = Instant::now();
            for (ds, buf) in datasets.iter().zip(&encoded_per_ds) {
                let d = (codec.decode)(buf, ds.rows, ds.width).unwrap();
                std::hint::black_box(&d);
            }
            dec_best_ns = dec_best_ns.min(t0.elapsed().as_nanos());
        }

        let enc_s = enc_best_ns as f64 / 1e9;
        let dec_s = dec_best_ns as f64 / 1e9;
        if ci == 0 {
            v2_enc_ms = enc_s * 1e3;
            v2_dec_ms = dec_s * 1e3;
        }
        results.push(CodecResult {
            name: codec.name,
            total_bytes,
            bpw: total_bytes as f64 * 8.0 / total_words as f64,
            pct_vs_v2: (1.0 - total_bytes as f64 / total_v2_bytes as f64) * 100.0,
            llama_pct: (1.0 - weighted_num / weighted_den) * 100.0,
            enc_mbs: (total_raw_bytes as f64 / 1e6) / enc_s,
            dec_mbs: (total_raw_bytes as f64 / 1e6) / dec_s,
            enc_ratio: (enc_s * 1e3) / v2_enc_ms,
            dec_ratio: (dec_s * 1e3) / v2_dec_ms,
        });
    }

    if emit_json {
        println!("{{");
        println!("  \"schema_version\": 1,");
        println!("  \"kind\": \"obpc_entropy_and_codec_cpu_surrogate_bench\",");
        println!("  \"evidence_class\": \"cpu_host_surrogate\",");
        println!("  \"measured_hardware_claims_permitted\": false,");
        println!("  \"host\": \"agent-dev-01 (16-core AMD EPYC-Milan, AVX2, single-core release timing)\",");
        println!("  \"method\": \"Exact lossless round-trip verified over real Llama 3.1 8B layer-0 BF16 activation fixtures (docs/measurements/llama31-8b-layer0-q/) and realistic Gaussian/heavy-tailed BF16 weights covering Q/K/V/O/Gate/Up/Down/Head roles and grids; best of 21 release iterations.\",");
        println!("  \"h200_reference_locator\": \"docs/measurements/llama31-8b-zstd-transport.json (413,119,360 real Llama 3.1 8B diagonal words: v2=14.1066 b/w, subblocks32=-4.990%, rice=-8.599%, patched=-9.600%, patched_or_rice=-11.250%)\",");
        println!("  \"total_words\": {total_words},");
        println!("  \"total_raw_v1_bytes\": {total_raw_bytes},");
        println!("  \"total_v2_bytes\": {total_v2_bytes},");
        println!(
            "  \"mean_h_msb2_bits_per_word\": {:.4},",
            total_h_msb2_bits / total_words as f64
        );
        println!(
            "  \"entropy_ceiling_pct_vs_v2\": {:.3},",
            (1.0 - total_h_msb2_bits / (total_v2_bytes as f64 * 8.0)) * 100.0
        );
        println!("  \"datasets\": [");
        for (i, ds) in datasets.iter().enumerate() {
            let comma = if i + 1 == datasets.len() { "" } else { "," };
            let mi = adjacent_diagonal_mi(&ds.sums, ds.rows, ds.width);
            println!(
                "    {{\"name\": \"{}\", \"rows\": {}, \"k\": {}, \"dw\": {}, \"dx\": {}, \"width\": {}, \"llama8b_role_weight\": {:.4}, \"v2_bytes\": {}, \"v2_bits_per_word\": {:.4}, \"adj_diag_mi_bits\": {:.4}}}{comma}",
                ds.name,
                ds.rows,
                ds.k,
                ds.dw,
                ds.dx,
                ds.width,
                ds.role_weight_in_llama8b,
                v2_sizes[i],
                v2_sizes[i] as f64 * 8.0 / ds.sums.len() as f64,
                mi
            );
        }
        println!("  ],");
        println!("  \"codecs\": [");
        for (i, r) in results.iter().enumerate() {
            let comma = if i + 1 == results.len() { "" } else { "," };
            println!(
                "    {{\"name\": \"{}\", \"bytes\": {}, \"bits_per_word\": {:.4}, \"reduction_pct_vs_v2\": {:.3}, \"llama8b_weighted_reduction_pct\": {:.3}, \"encode_raw_mb_s\": {:.1}, \"decode_raw_mb_s\": {:.1}, \"encode_vs_v2\": {:.3}, \"decode_vs_v2\": {:.3}}}{comma}",
                r.name,
                r.total_bytes,
                r.bpw,
                r.pct_vs_v2,
                r.llama_pct,
                r.enc_mbs,
                r.dec_mbs,
                r.enc_ratio,
                r.dec_ratio
            );
        }
        println!("  ],");
        println!(
            "  \"mode_counts_hybrid_128_r2\": {{\"zero\": {}, \"raw\": {}, \"pfor_index\": {}, \"pfor_bitmap\": {}, \"escaped_rice\": {}}},",
            st128.zero, st128.raw, st128.pfor_idx, st128.pfor_bmp, st128.erice
        );
        println!(
            "  \"mode_counts_hybrid_256_r2\": {{\"zero\": {}, \"raw\": {}, \"pfor_index\": {}, \"pfor_bitmap\": {}, \"escaped_rice\": {}}}",
            st256.zero, st256.raw, st256.pfor_idx, st256.pfor_bmp, st256.erice
        );
        println!("}}");
        return;
    }

    println!(
        "=== Optimized Lossless OBPC Codec Benchmark (Exact Round-Trip Verified, Release CPU) ==="
    );
    println!(
        "Total words: {} ({:.2} MB raw i32) | OBPC v2: {} B ({:.3} b/w) | H_msb2 ceiling: {:.3} b/w ({:+.2}% vs v2)\n",
        total_words,
        total_raw_bytes as f64 / 1e6,
        total_v2_bytes,
        total_v2_bytes as f64 * 8.0 / total_words as f64,
        total_h_msb2_bits / total_words as f64,
        (1.0 - total_h_msb2_bits / (total_v2_bytes as f64 * 8.0)) * 100.0,
    );
    println!(
        "{:22} | {:>7} | {:>8} | {:>8} | {:>10} | {:>10} | {:>11}",
        "Codec", "b/word", "vs v2", "Llama8B", "Enc MB/s", "Dec MB/s", "Enc/Dec x"
    );
    println!("{}", "-".repeat(92));
    for r in &results {
        println!(
            "{:22} | {:7.3} | {:+7.2}% | {:+7.2}% | {:10.1} | {:10.1} | {:4.2}x/{:4.2}x",
            r.name, r.bpw, r.pct_vs_v2, r.llama_pct, r.enc_mbs, r.dec_mbs, r.enc_ratio, r.dec_ratio
        );
    }

    let tot128 = st128.zero + st128.raw + st128.pfor_idx + st128.pfor_bmp + st128.erice;
    let tot256 = st256.zero + st256.raw + st256.pfor_idx + st256.pfor_bmp + st256.erice;
    println!("\n=== Block Mode Selection Breakdown ===");
    println!(
        "hybrid_128_r2 ({} blocks): Zero={:.1}%, Raw={:.1}%, PFOR-Idx={:.1}%, PFOR-Bmp={:.1}%, ERice={:.1}%",
        tot128,
        st128.zero as f64 * 100.0 / tot128 as f64,
        st128.raw as f64 * 100.0 / tot128 as f64,
        st128.pfor_idx as f64 * 100.0 / tot128 as f64,
        st128.pfor_bmp as f64 * 100.0 / tot128 as f64,
        st128.erice as f64 * 100.0 / tot128 as f64,
    );
    println!(
        "hybrid_256_r2 ({} blocks): Zero={:.1}%, Raw={:.1}%, PFOR-Idx={:.1}%, PFOR-Bmp={:.1}%, ERice={:.1}%",
        tot256,
        st256.zero as f64 * 100.0 / tot256 as f64,
        st256.raw as f64 * 100.0 / tot256 as f64,
        st256.pfor_idx as f64 * 100.0 / tot256 as f64,
        st256.pfor_bmp as f64 * 100.0 / tot256 as f64,
        st256.erice as f64 * 100.0 / tot256 as f64,
    );

    // Per-diagonal comparison on RealL0-GateUp
    let ds = datasets.iter().find(|d| d.name == "RealL0-GateUp").unwrap();
    println!("\n=== Per-Diagonal Breakdown on RealL0-GateUp (R=4096, K=4096, dw=6, dx=5) ===");
    println!(
        "  s | nz%    | v2 b/w | pfor128 | hyb128  | hyb256  | rans_m2 | H_msb2 | H_bl   | H_emp"
    );
    for s in 0..ds.width {
        let col_i32: Vec<i32> = (0..ds.rows).map(|r| ds.sums[r * ds.width + s]).collect();
        let col_u32: Vec<u32> = col_i32.iter().map(|&v| zigzag_enc(v)).collect();
        let nz = col_u32.iter().filter(|&&v| v != 0).count();
        let mut b = Vec::new();
        let sz = |f: EncodeFn, b: &mut Vec<u8>| {
            b.clear();
            f(b, &col_i32, ds.rows, 1);
            b.len() as f64 * 8.0 / ds.rows as f64
        };
        let v2_bw = sz(|d, x, _, w| encode_v2::<128>(d, x, w), &mut b);
        let pfor_bw = sz(|d, x, _, w| encode_pfor_fast::<128>(d, x, w), &mut b);
        let h128_bw = sz(
            |d, x, _, w| encode_hybrid_fast::<128, 2>(d, x, w, None),
            &mut b,
        );
        let h256_bw = sz(
            |d, x, _, w| encode_hybrid_fast::<256, 2>(d, x, w, None),
            &mut b,
        );
        let rans_bw = sz(encode_col_rans_msb2, &mut b);
        let h_m2 = msb2_model_entropy(&col_u32);
        let h_bl = bitlen_model_entropy(&col_u32);
        let h_emp = shannon_entropy_bits(&col_u32);
        println!(
            "  {:1} | {:5.1}% | {:6.2} | {:7.2} | {:7.2} | {:7.2} | {:7.2} | {:6.2} | {:6.2} | {:6.2}",
            s,
            nz as f64 * 100.0 / ds.rows as f64,
            v2_bw,
            pfor_bw,
            h128_bw,
            h256_bw,
            rans_bw,
            h_m2,
            h_bl,
            h_emp
        );
    }
}
