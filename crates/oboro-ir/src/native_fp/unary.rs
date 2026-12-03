//! Exact half-ULP acceptance sets for three unary functions on finite BF16 inputs.
//! The table uses the spacing of the *served* encoding at binade boundaries.

use super::NativeFpError;
use std::sync::OnceLock;

const DOMAIN: &[u8] = b"OBORO/BF16-unary-half-ulp-v1\0";
const BYTES: &[u8] = include_bytes!("bf16-unary-v1.bin");
const GROUPS: usize = 6;
const RECORD_BYTES: usize = 7;
const FINITE_END: u16 = 0x7f80;
const EMPTY: u16 = u16::MAX;

/// SHA-512 of the complete embedded table, including its versioned domain header.
/// The caller can bind this component digest in its model registration.
pub fn bf16_unary_table_digest() -> [u8; 64] {
    static DIGEST: OnceLock<[u8; 64]> = OnceLock::new();
    *DIGEST.get_or_init(|| oboro_core::sha512(BYTES))
}

/// Unary real function whose input and candidate output are supplied as raw BF16.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Bf16Unary {
    Exp,
    Sigmoid,
    Silu,
}

impl Bf16Unary {
    /// Returns the inclusive magnitudes of all finite BF16 outputs satisfying
    /// |served − f(input)| ≤ 0.5 ULP(served). A finite input may have no finite
    /// output in tolerance, or two valid outputs near a binade boundary.
    /// Positive magnitudes have the sign of the input for SiLU and are positive
    /// for the other operators. Both signed zero encodings represent real zero.
    pub fn accepted_magnitudes(self, input: u16) -> Result<Option<(u16, u16)>, NativeFpError> {
        let magnitude = finite_magnitude(input)?;
        Ok(table()?.lookup(self.group(input), magnitude))
    }

    /// Checks one clear input/output pair against the embedded numeric relation.
    pub fn check(self, input: u16, served: u16) -> Result<(), NativeFpError> {
        self.check_pair(table()?, input, served)
    }

    /// Checks all supplied positions in order. The caller authenticates the
    /// sources and the operation assigned to each position.
    pub fn check_rows(self, inputs: &[u16], served: &[u16]) -> Result<(), NativeFpError> {
        if inputs.is_empty() || inputs.len() != served.len() {
            return Err(NativeFpError::Shape);
        }
        let table = table()?;
        for (&x, &y) in inputs.iter().zip(served) {
            self.check_pair(table, x, y)?;
        }
        Ok(())
    }

    fn group(self, input: u16) -> usize {
        let start = match self {
            Self::Exp => 0,
            Self::Sigmoid => 2,
            Self::Silu => 4,
        };
        start + usize::from(input >> 15)
    }

    fn check_pair(self, table: &Table<'_>, input: u16, served: u16) -> Result<(), NativeFpError> {
        let x = finite_magnitude(input)?;
        let y = finite_magnitude(served)?;
        let negative = self == Self::Silu && input >> 15 != 0;
        if y != 0 && (served >> 15 != 0) != negative {
            return Err(NativeFpError::EnclosureMismatch);
        }
        match table.lookup(self.group(input), x) {
            Some((lower, upper)) if (lower..=upper).contains(&y) => Ok(()),
            _ => Err(NativeFpError::EnclosureMismatch),
        }
    }
}

fn finite_magnitude(bits: u16) -> Result<u16, NativeFpError> {
    let magnitude = bits & 0x7fff;
    if magnitude >= FINITE_END {
        return Err(NativeFpError::NonFinite);
    }
    Ok(magnitude)
}

struct Run {
    end: u16,
    low: u16,
    high: u16,
    stride: i8,
}

impl Run {
    fn at(&self, delta: u16) -> Option<(u16, u16)> {
        if self.low == EMPTY {
            return None;
        }
        // Table construction checks both ends of this common linear progression.
        let shift = i32::from(delta) * i32::from(self.stride);
        Some((
            (i32::from(self.low) + shift) as u16,
            (i32::from(self.high) + shift) as u16,
        ))
    }

    fn validate(&self, start: u16) -> bool {
        if self.end <= start || self.end > FINITE_END {
            return false;
        }
        if self.low == EMPTY {
            return self.high == EMPTY && self.stride == 0;
        }
        if self.low > self.high
            || self.high >= FINITE_END
            || self.high - self.low > 1
            || !(-1..=1).contains(&self.stride)
        {
            return false;
        }
        let last = i32::from(self.end - start - 1) * i32::from(self.stride);
        i32::from(self.low) + last >= 0 && i32::from(self.high) + last < i32::from(FINITE_END)
    }
}

struct Table<'a> {
    records: &'a [u8],
    offsets: [usize; GROUPS + 1],
}

fn table() -> Result<&'static Table<'static>, NativeFpError> {
    static TABLE: OnceLock<Result<Table<'static>, NativeFpError>> = OnceLock::new();
    TABLE
        .get_or_init(|| Table::parse(BYTES))
        .as_ref()
        .map_err(|error| *error)
}

impl<'a> Table<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, NativeFpError> {
        let data = bytes
            .strip_prefix(DOMAIN)
            .ok_or(NativeFpError::InvalidEncoding)?;
        let offset_bytes = (GROUPS + 1) * 4;
        let records = data
            .get(offset_bytes..)
            .ok_or(NativeFpError::InvalidEncoding)?;
        if records.len() % RECORD_BYTES != 0 {
            return Err(NativeFpError::InvalidEncoding);
        }
        let mut offsets = [0; GROUPS + 1];
        for (i, offset) in offsets.iter_mut().enumerate() {
            let at = i * 4;
            let raw = [data[at], data[at + 1], data[at + 2], data[at + 3]];
            *offset = usize::try_from(u32::from_le_bytes(raw))
                .map_err(|_| NativeFpError::InvalidEncoding)?;
        }
        if offsets[0] != 0
            || offsets[GROUPS] != records.len() / RECORD_BYTES
            || offsets.windows(2).any(|s| s[0] >= s[1])
        {
            return Err(NativeFpError::InvalidEncoding);
        }
        let table = Self { records, offsets };
        for group in offsets.windows(2) {
            let mut start = 0;
            for index in group[0]..group[1] {
                let run = table.run(index);
                if !run.validate(start) {
                    return Err(NativeFpError::InvalidEncoding);
                }
                start = run.end;
            }
            if start != FINITE_END {
                return Err(NativeFpError::InvalidEncoding);
            }
        }
        Ok(table)
    }

    fn run(&self, index: usize) -> Run {
        let start = index * RECORD_BYTES;
        let b = &self.records[start..start + RECORD_BYTES];
        Run {
            end: u16::from_le_bytes([b[0], b[1]]),
            low: u16::from_le_bytes([b[2], b[3]]),
            high: u16::from_le_bytes([b[4], b[5]]),
            stride: b[6] as i8,
        }
    }

    fn lookup(&self, group: usize, magnitude: u16) -> Option<(u16, u16)> {
        let mut lo = self.offsets[group];
        let mut hi = self.offsets[group + 1];
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.run(mid).end <= magnitude {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let start = if lo == self.offsets[group] {
            0
        } else {
            self.run(lo - 1).end
        };
        self.run(lo).at(magnitude - start)
    }
}

#[cfg(test)]
mod tests;
