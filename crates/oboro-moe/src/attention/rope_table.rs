//! Identity and CPU access for a shared, public Q14 rotary table.

use super::{validate_rope_q14_table, RopeLanePlan, RopePairLayout};
use crate::irope::{maverick_uses_irope, MAX_CONTEXT};
use crate::{MoeError, Vocabulary, IROPE_CHUNK_SIZE};
use core::fmt;
use oboro_core::{ArithmeticProfile, Sha512, Transcript512};

const HEAD_PAIRS: usize = 64;
const ROOT_DOMAIN: &[u8] = b"oboro/public/RoPE/Q14/table/v1";

/// Borrowed physical coefficients in (position, pair) order with contiguous pairs.
/// The two columns have 64 entries per position, including inactive pairs.
pub struct RopeQ14Table<'a> {
    model: Vocabulary,
    plan: RopeLanePlan,
    positions: usize,
    cos: &'a [i16],
    sin: &'a [i16],
    root: [u8; 64],
}

impl fmt::Debug for RopeQ14Table<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RopeQ14Table")
            .field("model", &self.model)
            .field("plan", &self.plan)
            .field("positions", &self.positions)
            .finish_non_exhaustive()
    }
}

impl<'a> RopeQ14Table<'a> {
    /// Validate every coefficient and compute the clear reference table identifier.
    ///
    /// The SHA-512 preimage starts with `oboro/public/RoPE/Q14/table/v1`, then the
    /// RFC-0001 model ID (1 or 2, u32 LE), layout (0 or 1, u8), rotary width
    /// (u8), and physical position count (u32 LE). For each position, append
    /// 64 (cos, sin) pairs, each encoded as two signed i16 LE values.
    pub fn new(
        model: Vocabulary,
        layout: RopePairLayout,
        positions: usize,
        rotary_width: usize,
        cos: &'a [i16],
        sin: &'a [i16],
    ) -> Result<Self, MoeError> {
        let plan = RopeLanePlan::new(layout, rotary_width)?;
        let (model_id, max_positions) = match model {
            Vocabulary::Llama3_8B => (1u32, MAX_CONTEXT),
            Vocabulary::Maverick => (2, IROPE_CHUNK_SIZE),
        };
        if !(1..=max_positions).contains(&positions)
            || cos.len() != positions * HEAD_PAIRS
            || sin.len() != cos.len()
        {
            return Err(MoeError::InvalidRopeGeometry);
        }
        validate_rope_q14_table(cos, sin)?;

        let mut hash = Sha512::new();
        hash.update(ROOT_DOMAIN);
        hash.update(&model_id.to_le_bytes());
        let layout_byte = match layout {
            RopePairLayout::AdjacentBit0 => 0,
            RopePairLayout::HalfHeadBit6 => 1,
        };
        hash.update(&[layout_byte, rotary_width as u8]);
        hash.update(&(positions as u32).to_le_bytes());
        let mut row = [0u8; HEAD_PAIRS * 4];
        for (c_row, s_row) in cos
            .chunks_exact(HEAD_PAIRS)
            .zip(sin.chunks_exact(HEAD_PAIRS))
        {
            for ((bytes, c), s) in row.chunks_exact_mut(4).zip(c_row).zip(s_row) {
                bytes[..2].copy_from_slice(&c.to_le_bytes());
                bytes[2..].copy_from_slice(&s.to_le_bytes());
            }
            hash.update(&row);
        }
        Ok(Self {
            model,
            plan,
            positions,
            cos,
            sin,
            root: hash.finalize(),
        })
    }

    /// The clear reference digest for registering independently trusted public coefficients.
    pub fn root(&self) -> [u8; 64] {
        self.root
    }

    /// Bind one table for the entire inference schedule before drawing challenges.
    /// The caller takes the expected model, plan, and context length from the authorized
    /// schedule, and the expected root from an independently trusted registration or
    /// statement prepared with this table encoding. Structural statement decoding alone
    /// does not establish those inputs or the registered frequency and rounding rules.
    /// The caller binds the complete independently authorized statement, including
    /// session and context, before deriving challenges. This event identifies the table.
    pub fn bind(
        self,
        transcript: &mut Transcript512,
        expected_model: Vocabulary,
        expected_plan: RopeLanePlan,
        context_len: usize,
        expected_root: &[u8; 64],
    ) -> Result<BoundRopeQ14Table<'a>, MoeError> {
        match transcript.arithmetic_profile() {
            Some(ArithmeticProfile::ExactCqis12M31WorldB | ArithmeticProfile::ExactCqis16M31Td)
            | None => {}
            Some(_) => return Err(MoeError::UnsupportedRopeProfile),
        }
        if self.model != expected_model
            || self.plan != expected_plan
            || !(1..=MAX_CONTEXT).contains(&context_len)
        {
            return Err(MoeError::InvalidRopeGeometry);
        }
        let needed = match self.model {
            Vocabulary::Llama3_8B => context_len,
            Vocabulary::Maverick => context_len.min(IROPE_CHUNK_SIZE),
        };
        if self.positions < needed {
            return Err(MoeError::InvalidRopeGeometry);
        }
        if &self.root != expected_root {
            return Err(MoeError::RopeRootMismatch);
        }
        transcript.absorb_phase1_root(b"rope_2d_root", &self.root)?;
        Ok(BoundRopeQ14Table {
            table: self,
            context_len,
        })
    }
}

/// Active (cosine, sine) columns borrowed from one position in the physical table.
pub type RopeQ14Row<'a> = (&'a [i16], &'a [i16]);

/// One authenticated coefficient source shared across all layers and all Q/K heads.
#[derive(Debug)]
pub struct BoundRopeQ14Table<'a> {
    table: RopeQ14Table<'a>,
    context_len: usize,
}

impl<'a> BoundRopeQ14Table<'a> {
    /// Rotate using both the coefficients and lane layout authorized by this receipt.
    /// NoPE and zero-width layers leave the input unchanged.
    pub fn rotate_head(
        &self,
        layer: usize,
        position: usize,
        input: &[i16; 128],
    ) -> Result<[i16; 128], MoeError> {
        match self.row(layer, position)? {
            Some((cos, sin)) => self.table.plan.rotate_q14(input, cos, sin),
            None => Ok(*input),
        }
    }

    /// Return the active cosine and sine slices for one model layer and absolute position.
    /// The slices borrow the original physical table. Maverick NoPE layers and zero
    /// rotary widths return `None` before accessing either coefficient column.
    pub fn row(&self, layer: usize, position: usize) -> Result<Option<RopeQ14Row<'a>>, MoeError> {
        if position >= self.context_len {
            return Err(MoeError::InvalidRopeGeometry);
        }
        let index = match self.table.model {
            Vocabulary::Llama3_8B if layer < 32 => position,
            Vocabulary::Maverick if layer < 48 && !maverick_uses_irope(layer) => return Ok(None),
            Vocabulary::Maverick if layer < 48 => position % IROPE_CHUNK_SIZE,
            _ => return Err(MoeError::InvalidRopeGeometry),
        };
        if self.table.plan.rotary_width() == 0 {
            return Ok(None);
        }
        let start = index * HEAD_PAIRS;
        let end = start + self.table.plan.rotary_width() / 2;
        Ok(Some((
            &self.table.cos[start..end],
            &self.table.sin[start..end],
        )))
    }
}

#[cfg(test)]
mod tests;
