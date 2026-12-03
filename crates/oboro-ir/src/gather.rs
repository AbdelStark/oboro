//! Selective host-side gathering of the hidden rows that feed the output head.
//! The caller supplies the authorized selection. All multilinear points here are MSB-first.

use crate::{weights::MAX_VARS, IrError};
use oboro_core::ExtensionField;

const MAX_ROW_BITS: usize = 20;
const MAX_ROWS: usize = 1 << MAX_ROW_BITS;

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidGatherGeometry { reason }
}

/// Evaluates the multilinear selector for a dyadic window of hidden rows.
///
/// For MSB-first points `z` and `q`, this computes
/// `sum_{0 <= i < 2^|q|} eq(q, i) * eq(z, offset + i)`.
/// The whole window must fit in the source cube of at most 20 variables.
/// Uses two carry states and linear time in the number of source variables.
pub fn shifted_eq<F: ExtensionField>(z: &[F], offset: usize, q: &[F]) -> Result<F, IrError> {
    if z.len() > MAX_ROW_BITS || q.len() > z.len() {
        return Err(invalid("invalid shifted equality point dimensions"));
    }
    if offset > (1usize << z.len()) - (1usize << q.len()) {
        return Err(invalid("shifted equality window exceeds source cube"));
    }

    // After processing a high prefix, mass[c] is its contribution conditioned on
    // carry c entering from the unprocessed low bits. The top may not overflow.
    let mut mass = [F::ONE, F::ZERO];
    let left_pad = z.len() - q.len();
    for (i, &source) in z.iter().enumerate() {
        let input = if i < left_pad {
            F::ZERO
        } else {
            q[i - left_pad]
        };
        let source_zero = F::ONE - source;
        let input_zero = F::ONE - input;
        let equal_bits = source_zero * input_zero + source * input;
        // A single increment maps input 0 to output 1 (no outgoing carry)
        // and input 1 to output 0 (one outgoing carry).
        let incremented = source * input_zero * mass[0] + source_zero * input * mass[1];
        let offset_bit = (offset >> (z.len() - 1 - i)) & 1;
        mass = if offset_bit == 0 {
            [equal_bits * mass[0], incremented]
        } else {
            [incremented, equal_bits * mass[1]]
        };
    }
    Ok(mass[0]) // no carry enters the least-significant bit
}

fn eq_index<F: ExtensionField>(point: &[F], index: usize) -> F {
    point
        .iter()
        .rev()
        .enumerate()
        .fold(F::ONE, |value, (i, &r)| {
            value * if (index >> i) & 1 == 0 { F::ONE - r } else { r }
        })
}

/// Immutable, statement-ordered map from checked rows to real local hidden rows.
/// Row indices and hidden states are clear inputs to this host operation. A private
/// inference circuit must separately authenticate and constrain its own selection.
pub struct PreHeadGather {
    first_predicted_position: u32,
    total_rows: usize,
    checked_positions: Vec<u32>,
    // Exclusive checked indices ending each consecutive run of local hidden rows.
    run_ends: Vec<usize>,
}

impl PreHeadGather {
    /// Selects distinct local hidden-row indices exactly in the supplied order.
    /// The caller resolves the model's prefix or beginning-of-sequence convention.
    pub fn new(total_rows: usize, checked_positions: &[u32]) -> Result<Self, IrError> {
        Self::from_output_positions(total_rows, 0, checked_positions)
    }

    /// Converts authorized output positions to local hidden rows. Row zero supplies
    /// the logits for `first_predicted_position` and row j supplies those for
    /// `first_predicted_position + j`. This origin must come from the trusted
    /// inference schedule so the predicting state precedes the output token.
    pub fn from_output_positions(
        total_rows: usize,
        first_predicted_position: u32,
        output_positions: &[u32],
    ) -> Result<Self, IrError> {
        if !(1..=MAX_ROWS).contains(&total_rows)
            || output_positions.is_empty()
            || output_positions.len() > total_rows
        {
            return Err(invalid("invalid hidden or checked row count"));
        }
        let last = first_predicted_position
            .checked_add((total_rows - 1) as u32)
            .ok_or_else(|| invalid("output position range overflows"))?;
        let mut seen = vec![0u64; total_rows.div_ceil(64)];
        let mut checked_positions = Vec::with_capacity(output_positions.len());
        let mut run_ends = Vec::new();
        for (i, &position) in output_positions.iter().enumerate() {
            if !(first_predicted_position..=last).contains(&position) {
                return Err(invalid("checked position outside hidden row schedule"));
            }
            let row = position - first_predicted_position;
            let word = &mut seen[row as usize / 64];
            let bit = 1 << (row % 64);
            if *word & bit != 0 {
                return Err(invalid("duplicate checked position"));
            }
            *word |= bit;
            if i != 0 && checked_positions[i - 1] + 1 != row {
                run_ends.push(i);
            }
            checked_positions.push(row);
        }
        run_ends.push(checked_positions.len());
        Ok(Self {
            first_predicted_position,
            total_rows,
            checked_positions,
            run_ends,
        })
    }

    /// Number of real rows in the local hidden table.
    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    /// Output position predicted by local row zero in the supplied schedule.
    pub fn first_predicted_position(&self) -> u32 {
        self.first_predicted_position
    }

    /// Local row indices in the order used by both gathering and the selector.
    pub fn checked_positions(&self) -> &[u32] {
        &self.checked_positions
    }

    /// Copies only the selected real rows from a row-major clear hidden table.
    pub fn gather_rows<T: Copy>(&self, hidden: &[T], width: usize) -> Result<Vec<T>, IrError> {
        if width == 0 || self.total_rows.checked_mul(width) != Some(hidden.len()) {
            return Err(invalid("hidden table dimensions disagree with its length"));
        }
        self.copy_checked_rows(width, |row| {
            let start = row * width;
            Ok(&hidden[start..start + width])
        })
    }

    /// Gathers from physical token-major segments with at most `MAX_VARS` variables
    /// after independently padding the row and width axes. The caller supplies the
    /// ordered physical row counts and a reader for (segment index, local row).
    /// The last segment may be short. Its extent and every other extent are checked
    /// before the reader is called. Every returned row must contain exactly `width`
    /// real cells. Source authentication is the caller's responsibility.
    pub fn gather_segmented_rows<'a, T: 'a + Copy>(
        &self,
        width: usize,
        segment_row_counts: &[usize],
        mut read_row: impl FnMut(usize, usize) -> Result<&'a [T], IrError>,
    ) -> Result<Vec<T>, IrError> {
        if width == 0 || width > 1 << MAX_VARS {
            return Err(invalid("hidden width exceeds physical segment geometry"));
        }
        let row_bits = u32::from(MAX_VARS) - width.next_power_of_two().ilog2();
        let rows_per_segment = 1usize << row_bits;
        if segment_row_counts.len() != self.total_rows.div_ceil(rows_per_segment)
            || segment_row_counts.iter().enumerate().any(|(i, &rows)| {
                rows != rows_per_segment.min(self.total_rows - i * rows_per_segment)
            })
        {
            return Err(invalid(
                "hidden segment extents disagree with gather geometry",
            ));
        }
        self.copy_checked_rows(width, |row| {
            read_row(row / rows_per_segment, row % rows_per_segment)
        })
    }

    fn copy_checked_rows<'a, T: 'a + Copy>(
        &self,
        width: usize,
        mut read_row: impl FnMut(usize) -> Result<&'a [T], IrError>,
    ) -> Result<Vec<T>, IrError> {
        let count = self
            .checked_positions
            .len()
            .checked_mul(width)
            .ok_or_else(|| invalid("checked hidden table length overflows"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| invalid("checked hidden table exceeds allocation capacity"))?;
        for &row in &self.checked_positions {
            let values = read_row(row as usize)?;
            if values.len() != width {
                return Err(invalid("selected hidden row has the wrong width"));
            }
            out.extend_from_slice(values);
        }
        Ok(out)
    }

    /// Evaluates `sum_i eq(checked_point, i) * eq(source_point, checked_positions[i])`
    /// over real checked rows. Both cubes extend by zero beyond their real row counts.
    /// A dyadic consecutive selection needs one shifted equality evaluation.
    pub fn selector<F: ExtensionField>(
        &self,
        source_point: &[F],
        checked_point: &[F],
    ) -> Result<F, IrError> {
        if source_point.len() != self.total_rows.next_power_of_two().ilog2() as usize
            || checked_point.len()
                != self.checked_positions.len().next_power_of_two().ilog2() as usize
        {
            return Err(invalid(
                "selector point dimensions disagree with gather plan",
            ));
        }
        let mut selected = F::ZERO;
        let mut start = 0usize;
        for &end in &self.run_ends {
            // Cover this consecutive run with aligned dyadic blocks of *checked*
            // indices. The fixed high prefix supplies its mass, while shifted_eq
            // maps the free low bits to the (possibly unaligned) source offset.
            while start < end {
                let bits = start.trailing_zeros().min((end - start).ilog2()) as usize;
                let (prefix, suffix) = checked_point.split_at(checked_point.len() - bits);
                let high_mass = eq_index(prefix, start >> bits);
                let offset = self.checked_positions[start] as usize;
                selected += high_mass * shifted_eq(source_point, offset, suffix)?;
                start += 1 << bits;
            }
        }
        Ok(selected)
    }
}

#[cfg(test)]
mod tests;
