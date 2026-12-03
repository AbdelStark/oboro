//! Clear integer execution with independently registered, byte-exact nonlinear tables.
//! A model supplies the table parameters and expected digests before row evaluation.
//! These local table digests do not define the aggregate manifest `lut_digest`.

use crate::{DigitGrouping, GroupedDigits, IrError};
use oboro_core::{check_integer_span, Redacted, Sha512};

const SILU_TAG: &[u8] = b"OBORO-CQIS-SILU-I16-V1\0";
const EXP_TAG: &[u8] = b"OBORO-CQIS-EXP-NEAREST-U16-V1\0";
const BLOCK_KEYS: usize = 1024;
const MAX_CONTEXT: usize = 1 << 20;

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidCqis { reason }
}

fn check_table_digest(
    tag: &[u8],
    parameters: &[u8],
    entries: impl Iterator<Item = [u8; 2]>,
    expected: &[u8; 64],
) -> Result<(), IrError> {
    let mut sha = Sha512::new();
    sha.update(tag);
    sha.update(parameters);
    for entry in entries {
        sha.update(&entry);
    }
    if &sha.finalize() != expected {
        return Err(invalid("nonlinear table digest differs from registration"));
    }
    Ok(())
}

fn span(max_abs: i128) -> Result<(), IrError> {
    check_integer_span(max_abs).map_err(|e| IrError::ContractionSpanOverflow { max_abs: e.max_abs })
}

/// Signed nearest SiLU values at gate codes -32768 through 32767 in order.
/// Registration certifies rounding of 2^E · SiLU(g · 2^-F) to nearest, ties away.
pub struct SiluTable<'a> {
    entries: &'a [i16],
    input_frac: u8,
    output_frac: u8,
}

impl<'a> SiluTable<'a> {
    /// SHA-512 covers `OBORO-CQIS-SILU-I16-V1\0`, bytes F,E, then 65536 signed
    /// little-endian i16 entries. F is in `0..=30`, E in `0..=14`, and `E <= F`
    /// is necessary to fit the entire signed gate domain. The caller obtains
    /// the expected digest independently.
    pub fn import(
        entries: &'a [i16],
        input_frac: u8,
        output_frac: u8,
        expected: &[u8; 64],
    ) -> Result<Self, IrError> {
        // If E > F, F <= 13 and the largest positive code has x near 4
        // or greater. Scaling its SiLU by 2^E overflows i16.
        if input_frac > 30
            || output_frac > 14
            || output_frac > input_frac
            || entries.len() != 1 << 16
        {
            return Err(invalid("invalid SiLU table dimensions or fractions"));
        }
        // SiLU preserves sign and vanishes at zero. Its negative magnitude is
        // strictly below one before scaling, so i16::MIN is impossible at E <= 14.
        if entries[32768] != 0
            || entries[..32768].iter().any(|&v| v > 0 || v == i16::MIN)
            || entries[32769..].iter().any(|&v| v < 0)
        {
            return Err(invalid("invalid signed SiLU table range or origin"));
        }
        check_table_digest(
            SILU_TAG,
            &[input_frac, output_frac],
            entries.iter().copied().map(i16::to_le_bytes),
            expected,
        )?;
        Ok(Self {
            entries,
            input_frac,
            output_frac,
        })
    }

    pub fn input_fraction_bits(&self) -> u8 {
        self.input_frac
    }

    pub fn output_fraction_bits(&self) -> u8 {
        self.output_frac
    }

    pub fn lookup(&self, gate: i16) -> i16 {
        self.entries[(i32::from(gate) - i32::from(i16::MIN)) as usize]
    }

    /// The gate uses the registered input fraction. Each product is the exact
    /// signed integer up × silu_q(gate), with no intermediate rounding.
    pub fn swiglu_group(
        &self,
        gates: &[i16; 128],
        up: &[i16; 128],
        up_frac: u8,
    ) -> Result<GatedGroup, IrError> {
        if up_frac > 30 {
            return Err(invalid("invalid up projection fraction"));
        }
        let product = |lane: usize| i32::from(self.lookup(gates[lane])) * i32::from(up[lane]);
        let conversion = RowConversion128::from_lanes(product)?;
        let raw_digits = (0..128)
            .map(|lane| DigitGrouping::Grouped4.decompose(product(lane)))
            .collect::<Result<_, _>>()?;
        Ok(GatedGroup {
            raw_digits,
            conversion,
            fraction_bits: up_frac + self.output_frac,
        })
    }
}

/// One dynamic 128-lane conversion. Winner is the first lane attaining max |x|.
/// Zero groups have winner, scale, and all signed codes equal to zero.
pub struct RowConversion128 {
    winner: Redacted<u8>,
    scale: Redacted<u32>,
    codes: Redacted<[i8; 128]>,
}

impl RowConversion128 {
    /// Convert signed i32 integers in host arithmetic, including i32::MIN.
    /// A caller requesting an i32 digit representation of a restored value must
    /// also satisfy the range check in `restored_digits`.
    pub fn new(values: &[i32; 128]) -> Result<Self, IrError> {
        Self::from_lanes(|lane| values[lane])
    }

    pub fn from_i16(values: &[i16; 128]) -> Result<Self, IrError> {
        Self::from_lanes(|lane| i32::from(values[lane]))
    }

    fn from_lanes(value: impl Fn(usize) -> i32) -> Result<Self, IrError> {
        // Magnitudes are u32, including abs(i32::MIN). This comparison runs
        // in host integers and does not assert a wide difference constraint in M31.
        let mut max = 0;
        let mut winner = 0;
        for lane in 0..128 {
            let mag = value(lane).unsigned_abs();
            if mag > max {
                max = mag;
                winner = lane as u8;
            }
        }
        let scale = max.div_ceil(127);
        let mut codes = Redacted::new([0i8; 128]);
        if let Some(divisor) = core::num::NonZeroU32::new(scale) {
            for (lane, code) in codes.expose_secret_mut().iter_mut().enumerate() {
                let x = value(lane);
                // Nearest with ties away. The scale bound gives magnitude <= 127.
                let mag = (x.unsigned_abs() + scale / 2) / divisor.get();
                *code = i8::try_from(x.signum() * mag as i32)
                    .map_err(|_| invalid("row conversion code exceeds i8"))?;
            }
        }
        Ok(Self {
            winner: Redacted::new(winner),
            scale: Redacted::new(scale),
            codes,
        })
    }

    pub fn winner(&self) -> u8 {
        *self.winner.expose_secret()
    }

    pub fn scale(&self) -> u32 {
        *self.scale.expose_secret()
    }

    pub fn codes(&self) -> &[i8; 128] {
        self.codes.expose_secret()
    }

    /// Canonical digits of scale × code for a dynamically converted down input.
    pub fn restored_digits(&self, lane: usize) -> Result<GroupedDigits, IrError> {
        let &code = self
            .codes()
            .get(lane)
            .ok_or_else(|| invalid("invalid row lane"))?;
        let restored = i64::from(code) * i64::from(self.scale());
        let value =
            i32::try_from(restored).map_err(|_| invalid("restored row value exceeds i32"))?;
        DigitGrouping::Grouped4.decompose(value)
    }
}

pub struct GatedGroup {
    raw_digits: Vec<GroupedDigits>,
    conversion: RowConversion128,
    fraction_bits: u8,
}

impl GatedGroup {
    /// Canonical Grouped4 digits of the true gated products before conversion.
    pub fn raw_digits(&self) -> &[GroupedDigits] {
        &self.raw_digits
    }

    pub fn conversion(&self) -> &RowConversion128 {
        &self.conversion
    }

    /// Both pre-conversion products and restored values use this binary fraction.
    pub fn fraction_bits(&self) -> u8 {
        self.fraction_bits
    }
}

/// Imported direct nearest-exp values indexed by the nonnegative integer m − score.
/// Registration certifies nearest rounding of 2^E · exp(-index / 2^F).
pub struct DirectExpTable<'a> {
    entries: &'a [u16],
    input_frac: u8,
    output_frac: u8,
}

impl<'a> DirectExpTable<'a> {
    /// SHA-512 covers `OBORO-CQIS-EXP-NEAREST-U16-V1\0`, bytes B,F,E, then
    /// 2^B + 1 little-endian u16 entries. B=7..15, F=0..30, E=0..14.
    pub fn import(
        entries: &'a [u16],
        domain_bits: u8,
        input_frac: u8,
        output_frac: u8,
        expected: &[u8; 64],
    ) -> Result<Self, IrError> {
        if !(7..=15).contains(&domain_bits)
            || input_frac > 30
            || output_frac > 14
            || entries.len() != (1usize << domain_bits) + 1
        {
            return Err(invalid("invalid nearest exp table dimensions or fractions"));
        }
        if entries[0] != 1u16 << output_frac || entries.windows(2).any(|p| p[0] < p[1]) {
            return Err(invalid("invalid nearest exp table origin or order"));
        }
        // Accepted score differences are nonnegative and confined to the table.
        span(1i128 << domain_bits)?;
        check_table_digest(
            EXP_TAG,
            &[domain_bits, input_frac, output_frac],
            entries.iter().copied().map(u16::to_le_bytes),
            expected,
        )?;
        Ok(Self {
            entries,
            input_frac,
            output_frac,
        })
    }

    pub fn input_fraction_bits(&self) -> u8 {
        self.input_frac
    }

    pub fn output_fraction_bits(&self) -> u8 {
        self.output_frac
    }

    pub fn lookup(&self, difference: u32) -> Result<u16, IrError> {
        self.entries
            .get(difference as usize)
            .copied()
            .ok_or_else(|| invalid("score difference outside registered exp domain"))
    }

    /// Exact-PV mode for one output feature of one clear causal row. Scores
    /// start at absolute key zero in the table's input units. The layer schedule
    /// supplies a block-aligned earliest key and includes the query's own key.
    /// Each value is the restored integer (code × registered scale), in 2^-value_frac
    /// units. A single final division rounds to nearest, ties away, in output units.
    /// No rounded intermediate PV blocks or per-key normalized weights are used.
    pub fn causal_pv(
        &self,
        scores: &[i32],
        restored_values: &[i32],
        first_key: usize,
        query: usize,
        value_frac: u8,
        output_frac: u8,
    ) -> Result<NormalizedPv, IrError> {
        if scores.len() > MAX_CONTEXT
            || scores.len() != restored_values.len()
            || query >= scores.len()
            || first_key > query
            || first_key % BLOCK_KEYS != 0
            || value_frac > 30
            || output_frac > 30
        {
            return Err(invalid("invalid exact PV row geometry or fractions"));
        }
        let active = &scores[first_key..=query];
        let mut winner = first_key;
        let mut max_score = active[0];
        for (i, &score) in active.iter().enumerate().skip(1) {
            if score > max_score {
                max_score = score;
                winner = i + first_key;
            }
        }

        // Two legal block carries each lie in [0, 1024 * 2^E]. Global sums
        // can exceed M31 and are kept in wide host integers throughout.
        span((BLOCK_KEYS as i128) << self.output_frac)?;
        let mut partition = 0u64;
        let mut numerator = 0i128;
        let mut block_sums = Vec::with_capacity(active.len().div_ceil(BLOCK_KEYS));
        let values = &restored_values[first_key..=query];
        for (s_block, v_block) in active.chunks(BLOCK_KEYS).zip(values.chunks(BLOCK_KEYS)) {
            let mut subtotal = 0u32;
            for (&score, &v) in s_block.iter().zip(v_block) {
                let difference = (i64::from(max_score) - i64::from(score)) as u32;
                let p = self.lookup(difference)?;
                subtotal += u32::from(p);
                numerator += i128::from(p) * i128::from(v);
            }
            block_sums.push(subtotal);
            partition += u64::from(subtotal);
        }
        // At the winning key p = 2^E. |numerator| <= 2^(20+14+31);
        // rescaling by up to 30 additional bits fits exactly in i128.
        let shift = i32::from(output_frac) - i32::from(value_frac);
        let magnitude = numerator.abs() << shift.max(0);
        let denominator = i128::from(partition) << (-shift).max(0);
        let rounded =
            (magnitude / denominator) + i128::from(2 * (magnitude % denominator) >= denominator);
        let output = i16::try_from(numerator.signum() * rounded)
            .map_err(|_| invalid("normalized PV output exceeds i16"))?;
        Ok(NormalizedPv {
            winner,
            max_score,
            block_sums,
            partition,
            output,
        })
    }
}

/// Clear outputs in ascending absolute block order beginning at the caller's first key.
pub struct NormalizedPv {
    pub winner: usize,
    pub max_score: i32,
    pub block_sums: Vec<u32>,
    pub partition: u64,
    pub output: i16,
}

#[cfg(test)]
mod tests;
