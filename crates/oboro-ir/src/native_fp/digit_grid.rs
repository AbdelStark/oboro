//! Public BF16 projections decomposed into signed base-128 digit-plane products.

use super::{accumulator::ExactDot, bf16::decode, NativeFpError, MAX_NATIVE_DOT_LEN};
use oboro_core::check_integer_span;

const DIGIT_BITS: i32 = 7;
const DIGIT_MAX: i32 = 127;

/// A finite operand equals the sum of `digit[i] × 2^(exponent + 7i)`.
/// Every nonzero digit has the sign of the operand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bf16DigitGrid {
    exponent: i32,
    count: u8,
}

// An eight-bit significand occupies at most two adjacent radix-128 digits.
#[derive(Clone, Copy)]
struct DigitPair {
    index: usize,
    low: i8,
    high: i8,
}

impl Bf16DigitGrid {
    /// Reconstruct the public layout from its binary unit and radix-128 digit
    /// count. The caller authenticates these values with the registered source.
    pub fn from_descriptor(exponent: i32, digit_count: usize) -> Result<Self, NativeFpError> {
        // The least subnormal bit is 2^-133 and the largest occupied bit is 2^127.
        if !(-133..=127).contains(&exponent)
            || !(1..=(1 + (127 - exponent) / DIGIT_BITS) as usize).contains(&digit_count)
        {
            return Err(NativeFpError::InvalidEncoding);
        }
        Ok(Self {
            exponent,
            count: digit_count as u8,
        })
    }

    /// Minimal binary unit and radix width covering every nonzero operand.
    /// Both zero encodings occupy no bits; an all-zero set uses one digit at 2^0.
    pub fn from_words(words: &[u16]) -> Result<Self, NativeFpError> {
        if words.is_empty() {
            return Err(NativeFpError::Shape);
        }
        // Single pass over unsigned magnitudes `m = raw & 0x7fff`:
        // - Any nonfinite word has `m >= 0x7f80`, caught by `max_mag >= 0x7f80`.
        // - Highest occupied bit is monotonically nondecreasing in `m`, so `max_mag`
        //   uniquely determines `highest`.
        // - `min_nz` gives an immediate upper bound on `lowest`; only words whose
        //   minimum possible bit `(m >> 7).max(1) - 134` is below `lowest` can refine it.
        let mut max_mag = 0u16;
        let mut min_nz = u16::MAX;
        for &raw in words {
            let m = raw & 0x7fff;
            max_mag = max_mag.max(m);
            let nz = if m == 0 { u16::MAX } else { m };
            min_nz = min_nz.min(nz);
        }
        if max_mag >= 0x7f80 {
            return Err(NativeFpError::NonFinite);
        }
        if min_nz == u16::MAX {
            return Self::from_descriptor(0, 1);
        }
        let highest = if max_mag >= 0x0080 {
            i32::from(max_mag >> 7) - 127
        } else {
            -133 + max_mag.ilog2() as i32
        };
        #[inline]
        fn lowest_bit_of_mag(m: u16) -> i32 {
            if m >= 0x0080 {
                let sig = u32::from((m & 0x7f) | 0x80);
                i32::from(m >> 7) - 134 + sig.trailing_zeros() as i32
            } else {
                -133 + u32::from(m).trailing_zeros() as i32
            }
        }
        let mut lowest = lowest_bit_of_mag(min_nz);
        let limit_exp = lowest + 134;
        let min_exp = i32::from((min_nz >> 7).max(1));
        if limit_exp > min_exp {
            let threshold = (limit_exp as u16) << 7;
            for &raw in words {
                let m = raw & 0x7fff;
                if m != 0 && m < threshold {
                    lowest = lowest.min(lowest_bit_of_mag(m));
                }
            }
        }
        Self::from_descriptor(lowest, (1 + (highest - lowest) / DIGIT_BITS) as usize)
    }

    pub fn exponent(self) -> i32 {
        self.exponent
    }
    pub fn len(self) -> usize {
        self.count.into()
    }
    pub fn is_empty(self) -> bool {
        self.count == 0
    }

    /// Map each normal BF16 biased exponent to its first radix-128 plane
    /// and bit shift when both possible destinations exist. For every
    /// other word, including subnormals, use [`Self::digit_pair`].
    #[inline]
    pub fn normal_digit_offsets(self) -> [Option<(u8, u8)>; 256] {
        let mut offsets = [None; 256];
        // The smallest grid exponent is -133, so the first entry is at least 1.
        let first = (self.exponent + 134) as usize;
        for (shift, entry) in offsets[..255]
            .iter_mut()
            .skip(first)
            .take(7 * (self.len() - 1))
            .enumerate()
        {
            *entry = Some(((shift / 7) as u8, (shift % 7) as u8));
        }
        offsets
    }

    fn pair(self, raw: u16) -> Result<DigitPair, NativeFpError> {
        let (significand, biased) = decode(raw)?;
        let magnitude = significand.unsigned_abs() as u32;
        if magnitude == 0 {
            return Ok(DigitPair {
                index: 0,
                low: 0,
                high: 0,
            });
        }
        let trailing = magnitude.trailing_zeros();
        let offset = i32::from(biased) - 134 + trailing as i32 - self.exponent;
        if offset < 0 {
            return Err(NativeFpError::InvalidEncoding);
        }
        let index = (offset / DIGIT_BITS) as usize;
        let aligned = (magnitude >> trailing) << (offset % DIGIT_BITS);
        let sign = significand.signum() as i32;
        let high = (aligned as i32 >> DIGIT_BITS) * sign;
        if index >= self.len() || (high != 0 && index + 1 == self.len()) {
            return Err(NativeFpError::InvalidEncoding);
        }
        Ok(DigitPair {
            index,
            low: ((aligned as i32 & DIGIT_MAX) * sign) as i8,
            high: high as i8,
        })
    }

    /// One unsigned byte lane per (position, digit) plane, padded to the next
    /// power of two with signed zeros, then a unit lane. The byte bias is 128.
    pub fn pack_lanes(
        activations: &[&[u16]],
        grids: &[Self],
        k: usize,
    ) -> Result<Vec<u8>, NativeFpError> {
        if !(1..=MAX_NATIVE_DOT_LEN).contains(&k)
            || activations.len() != grids.len()
            || activations.iter().any(|x| x.len() != k)
        {
            return Err(NativeFpError::Shape);
        }
        let stride = k.next_power_of_two();
        let planes: usize = grids.iter().map(|x| x.len()).sum();
        // Keep the unit lane valid across the whole padded width. Padding
        // contributes exactly (128 - 128 * 1) * w = 0 for every weight.
        let size = (planes + 1)
            .checked_mul(stride)
            .ok_or(NativeFpError::Shape)?;
        let mut out = Vec::new();
        out.try_reserve_exact(size)
            .map_err(|_| NativeFpError::Bound)?;
        out.resize(size, 128);
        let (mut rest, ones) = out.split_at_mut(planes * stride);
        ones.fill(1);
        for (x, &grid) in activations.iter().zip(grids) {
            let (block, tail) = rest.split_at_mut(grid.len() * stride);
            rest = tail;
            let offsets = grid.normal_digit_offsets();
            for (i, &word) in x.iter().enumerate() {
                let Some((plane, shift)) = offsets[usize::from((word >> 7) & 255)] else {
                    let (plane, low, high) = grid.digit_pair(word)?;
                    block[plane * stride + i] = (low as u8).wrapping_add(128);
                    if high != 0 {
                        block[(plane + 1) * stride + i] = (high as u8).wrapping_add(128);
                    }
                    continue;
                };
                let start = usize::from(plane) * stride;
                let bits = ((word & 127) | 128) << shift;
                let sign = if word & 0x8000 == 0 { 1 } else { -1 };
                let bias = |v: u16| (128 + sign * v as i16) as u8;
                block[start + i] = bias(bits & 127);
                block[start + stride + i] = bias(bits >> 7);
            }
        }
        Ok(out)
    }

    /// The plane of an operand's low digit, then its low and high digits. The high
    /// digit belongs to the next plane and is zero when that plane does not exist.
    pub fn digit_pair(self, raw: u16) -> Result<(usize, i8, i8), NativeFpError> {
        let pair = self.pair(raw)?;
        Ok((pair.index, pair.low, pair.high))
    }

    /// Return the at most two nonzero (plane, coefficient) pairs in increasing plane order.
    pub fn nonzero_digits(
        self,
        raw: u16,
    ) -> Result<impl Iterator<Item = (usize, i8)>, NativeFpError> {
        let pair = self.pair(raw)?;
        Ok([(pair.index, pair.low), (pair.index + 1, pair.high)]
            .into_iter()
            .filter(|&(_, digit)| digit != 0))
    }

    /// Write every digit, least significant first. Reject a nonfinite operand
    /// or a value outside this grid before modifying the output.
    pub fn digits(self, raw: u16, out: &mut [i8]) -> Result<(), NativeFpError> {
        if out.len() != self.len() {
            return Err(NativeFpError::Shape);
        }
        let pair = self.pair(raw)?;
        out.fill(0);
        out[pair.index] = pair.low;
        if pair.high != 0 {
            out[pair.index + 1] = pair.high;
        }
        Ok(())
    }
}

/// Clear claims in output-major, weight-digit-major, input-digit-minor order.
pub struct Bf16ProjectionContractions {
    pub weight_grid: Bf16DigitGrid,
    pub input_grid: Bf16DigitGrid,
    pub sums: Vec<i32>,
    pub output_bits: Vec<u16>,
}

impl Bf16ProjectionContractions {
    /// Evaluate a row-major matrix and one activation, accumulating at most
    /// four signed digit products per pair of nonzero operands.
    pub fn from_operands(weights: &[u16], input: &[u16]) -> Result<Self, NativeFpError> {
        let k = input.len();
        contraction_bound(k)?;
        if weights.is_empty() || weights.len() % k != 0 {
            return Err(NativeFpError::Shape);
        }
        let rows = weights.len() / k;
        let weight_grid = Bf16DigitGrid::from_words(weights)?;
        let input_grid = Bf16DigitGrid::from_words(input)?;
        let inputs = input
            .iter()
            .map(|&raw| input_grid.pair(raw))
            .collect::<Result<Vec<_>, _>>()?;
        let stride = input_grid.len();
        let pairs = weight_grid.len() * stride;
        let len = rows.checked_mul(pairs).ok_or(NativeFpError::Shape)?;
        let mut sums = Vec::new();
        sums.try_reserve_exact(len)
            .map_err(|_| NativeFpError::Shape)?;
        sums.resize(len, 0);
        for (row, claims) in weights.chunks_exact(k).zip(sums.chunks_exact_mut(pairs)) {
            for (&raw, &x) in row.iter().zip(&inputs) {
                let w = weight_grid.pair(raw)?;
                let i = w.index * stride + x.index;
                claims[i] += i32::from(w.low) * i32::from(x.low);
                if x.high != 0 {
                    claims[i + 1] += i32::from(w.low) * i32::from(x.high);
                }
                if w.high != 0 {
                    claims[i + stride] += i32::from(w.high) * i32::from(x.low);
                    if x.high != 0 {
                        claims[i + stride + 1] += i32::from(w.high) * i32::from(x.high);
                    }
                }
            }
        }
        Self::from_sums(weight_grid, input_grid, k, rows, sums)
    }

    /// Bounds-check the digit-pair dot products and round each complete sum once.
    /// Claims are laid out as `[output][weight digit][activation digit]`. The
    /// caller authenticates their values against the operands before acceptance.
    pub fn from_sums(
        weight_grid: Bf16DigitGrid,
        input_grid: Bf16DigitGrid,
        k: usize,
        rows: usize,
        sums: Vec<i32>,
    ) -> Result<Self, NativeFpError> {
        let bound = contraction_bound(k)?;
        let pairs = weight_grid.len() * input_grid.len();
        if rows == 0 || rows.checked_mul(pairs) != Some(sums.len()) {
            return Err(NativeFpError::Shape);
        }
        let mut output_bits = Vec::new();
        output_bits
            .try_reserve_exact(rows)
            .map_err(|_| NativeFpError::Shape)?;
        for claims in sums.chunks_exact(pairs) {
            output_bits.push(round_row(weight_grid, input_grid, bound, claims)?);
        }
        Ok(Self {
            weight_grid,
            input_grid,
            sums,
            output_bits,
        })
    }

    /// Collapse each output's radix-128 digit-pair claims by their exponent sum.
    pub fn diagonals(&self) -> Result<Vec<i32>, NativeFpError> {
        let dw = self.weight_grid.len();
        let dx = self.input_grid.len();
        let rows = self.output_bits.len();
        if rows == 0 || rows.checked_mul(dw * dx) != Some(self.sums.len()) {
            return Err(NativeFpError::Shape);
        }
        let width = dw + dx - 1;
        let mut diagonals = Vec::with_capacity(rows * width);
        let mut row = vec![0i64; width];
        for pairs in self.sums.chunks_exact(dw * dx) {
            row.fill(0);
            for (i, plane) in pairs.chunks_exact(dx).enumerate() {
                for (j, &n) in plane.iter().enumerate() {
                    row[i + j] += i64::from(n);
                }
            }
            for &n in &row {
                diagonals.push(i32::try_from(n).map_err(|_| NativeFpError::Bound)?);
            }
        }
        Ok(diagonals)
    }

    /// Check each signed convolution diagonal's independent bound and reassemble
    /// the exact dyadic dot before its single BF16 rounding.
    pub fn verify_diagonal_outputs(
        weight: Bf16DigitGrid,
        input: Bf16DigitGrid,
        k: usize,
        rows: usize,
        diagonals: &[i32],
        outputs: &[u16],
    ) -> Result<(), NativeFpError> {
        if outputs.len() != rows {
            return Err(NativeFpError::Shape);
        }
        let mut words = outputs.iter();
        diagonal_rows(weight, input, k, rows, diagonals, |word| {
            if words.next() == Some(&word) {
                Ok(())
            } else {
                Err(NativeFpError::ClaimMismatch)
            }
        })
    }

    /// The served words that `verify_diagonal_outputs` accepts for these
    /// diagonals: each row's single BF16 rounding, under the same bounds.
    pub fn diagonal_outputs(
        weight: Bf16DigitGrid,
        input: Bf16DigitGrid,
        k: usize,
        rows: usize,
        diagonals: &[i32],
    ) -> Result<Vec<u16>, NativeFpError> {
        let mut words = Vec::with_capacity(rows);
        diagonal_rows(weight, input, k, rows, diagonals, |word| {
            words.push(word);
            Ok(())
        })?;
        Ok(words)
    }

    /// Check bounds and single-round each output from the supplied integer claims.
    /// The caller binds the grids and authenticates the claims against the operands.
    pub fn verify_outputs(
        weight_grid: Bf16DigitGrid,
        input_grid: Bf16DigitGrid,
        k: usize,
        rows: usize,
        sums: &[i32],
        outputs: &[u16],
    ) -> Result<(), NativeFpError> {
        let bound = contraction_bound(k)?;
        let pairs = weight_grid.len() * input_grid.len();
        if rows == 0 || outputs.len() != rows || Some(sums.len()) != rows.checked_mul(pairs) {
            return Err(NativeFpError::Shape);
        }
        for (claims, &expected) in sums.chunks_exact(pairs).zip(outputs) {
            if round_row(weight_grid, input_grid, bound, claims)? != expected {
                return Err(NativeFpError::ClaimMismatch);
            }
        }
        Ok(())
    }
}

/// The exact value of one row of diagonals: diagonal `s` weighs
/// `2^(exponent + DIGIT_BITS * s)`.
#[cfg(test)]
fn round_diagonals(row: &[i32], exponent: i32) -> Result<u16, NativeFpError> {
    if row.len() <= 5 {
        let total = row
            .iter()
            .rev()
            .fold(0i64, |t, &n| (t << DIGIT_BITS) + i64::from(n));
        return super::accumulator::round_dyadic64(total, exponent);
    }
    if row.len() <= 14 {
        let total = row
            .iter()
            .rev()
            .fold(0i128, |t, &n| (t << DIGIT_BITS) + i128::from(n));
        return super::accumulator::round_dyadic(total, exponent);
    }
    if row.len() <= 23 {
        let lo = row[..13]
            .iter()
            .rev()
            .fold(0i128, |t, &n| (t << DIGIT_BITS) + i128::from(n));
        let hi = row[13..]
            .iter()
            .rev()
            .fold(0i128, |t, &n| (t << DIGIT_BITS) + i128::from(n));
        return super::accumulator::round_dyadic192(lo, hi, exponent);
    }
    let mut dot = ExactDot::default();
    for (s, &n) in row.iter().enumerate() {
        dot.add(i128::from(n), exponent + DIGIT_BITS * s as i32)?;
    }
    dot.round_bf16()
}

/// Check that every diagonal in `row` lies in `[-bound, bound]` (`0 <= bound < 2^30`).
#[inline]
fn row_within_bound(row: &[i32], bound: i32) -> bool {
    let limit = (2 * bound) as u32;
    let mut bad = false;
    for &n in row {
        bad |= (n.wrapping_add(bound) as u32) > limit;
    }
    !bad
}

/// Check the shape and every diagonal's bound, then pass each row's single
/// BF16 rounding to `each`, in row order.
fn diagonal_rows(
    weight: Bf16DigitGrid,
    input: Bf16DigitGrid,
    k: usize,
    rows: usize,
    diagonals: &[i32],
    mut each: impl FnMut(u16) -> Result<(), NativeFpError>,
) -> Result<(), NativeFpError> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) {
        return Err(NativeFpError::Shape);
    }
    // A BF16 operand occupies at most two digit planes. Thus at most two
    // products per k contribute to one diagonal. Either diagonal may be
    // negative, hence the further factor of two for their difference.
    let bound = 2 * k as i32 * DIGIT_MAX * DIGIT_MAX;
    check_integer_span(2 * i128::from(bound)).map_err(|_| NativeFpError::Bound)?;
    let width = weight.len() + input.len() - 1;
    if rows == 0 || rows.checked_mul(width) != Some(diagonals.len()) {
        return Err(NativeFpError::Shape);
    }
    let exponent = weight.exponent() + input.exponent();
    // Hoist width dispatch outside the row loop so the fast folds specialize cleanly.
    if width <= 5 {
        for row in diagonals.chunks_exact(width) {
            if !row_within_bound(row, bound) {
                return Err(NativeFpError::Bound);
            }
            let total = row
                .iter()
                .rev()
                .fold(0i64, |t, &n| (t << DIGIT_BITS) + i64::from(n));
            each(super::accumulator::round_dyadic64(total, exponent)?)?;
        }
    } else if width <= 14 {
        for row in diagonals.chunks_exact(width) {
            if !row_within_bound(row, bound) {
                return Err(NativeFpError::Bound);
            }
            let total = row
                .iter()
                .rev()
                .fold(0i128, |t, &n| (t << DIGIT_BITS) + i128::from(n));
            each(super::accumulator::round_dyadic(total, exponent)?)?;
        }
    } else if width <= 23 {
        // Low 13 diagonals fit in `|lo| < 2^115`, high `<= 10` diagonals fit in `|hi| < 2^94`,
        // and `lo + hi * 2^91` fits in signed 192-bit arithmetic (`< 2^185`).
        for row in diagonals.chunks_exact(width) {
            if !row_within_bound(row, bound) {
                return Err(NativeFpError::Bound);
            }
            let lo = row[..13]
                .iter()
                .rev()
                .fold(0i128, |t, &n| (t << DIGIT_BITS) + i128::from(n));
            let hi = row[13..]
                .iter()
                .rev()
                .fold(0i128, |t, &n| (t << DIGIT_BITS) + i128::from(n));
            each(super::accumulator::round_dyadic192(lo, hi, exponent)?)?;
        }
    } else {
        for row in diagonals.chunks_exact(width) {
            if !row_within_bound(row, bound) {
                return Err(NativeFpError::Bound);
            }
            let mut dot = ExactDot::default();
            for (s, &n) in row.iter().enumerate() {
                dot.add(i128::from(n), exponent + DIGIT_BITS * s as i32)?;
            }
            each(dot.round_bf16()?)?;
        }
    }
    Ok(())
}

fn contraction_bound(k: usize) -> Result<i32, NativeFpError> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) {
        return Err(NativeFpError::Shape);
    }
    let bound = k as i32 * DIGIT_MAX * DIGIT_MAX;
    // Both the actual and claimed signed contractions lie in [-bound, bound].
    check_integer_span(2 * i128::from(bound)).map_err(|_| NativeFpError::Bound)?;
    Ok(bound)
}

fn round_row(
    w: Bf16DigitGrid,
    x: Bf16DigitGrid,
    bound: i32,
    claims: &[i32],
) -> Result<u16, NativeFpError> {
    let mut dot = ExactDot::default();
    for (i, w_plane) in claims.chunks_exact(x.len()).enumerate() {
        for (j, &coefficient) in w_plane.iter().enumerate() {
            if !(-bound..=bound).contains(&coefficient) {
                return Err(NativeFpError::Bound);
            }
            dot.add(
                i128::from(coefficient),
                w.exponent() + x.exponent() + DIGIT_BITS * (i + j) as i32,
            )?;
        }
    }
    dot.round_bf16()
}

#[cfg(test)]
mod tests;
