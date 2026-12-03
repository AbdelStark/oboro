//! CPU output-head projection in vocabulary-major order and its bounded logit domains.
use crate::{weights::MAX_VARS, IrError};
use core::ops::Range;
use oboro_core::Vocabulary;

const LOW_BITS: u32 = 16;
const VOCAB_ROWS: usize = 1 << LOW_BITS;
const CHECKED_ROWS: usize = 1 << (MAX_VARS as u32 - LOW_BITS);
const MAX_CHECKED: usize = 1 << 20;

/// One rectangular logit domain. Physical vocabulary rows exclude out-of-range IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadTile {
    checked_rows: Range<usize>,
    vocabulary_rows: Range<usize>,
}

impl HeadTile {
    pub fn checked_rows(&self) -> Range<usize> {
        self.checked_rows.clone()
    }

    pub fn vocabulary_rows(&self) -> Range<usize> {
        self.vocabulary_rows.clone()
    }

    /// Number of variables after padding the checked and low-16 vocabulary axes.
    pub fn logit_vars(&self) -> u32 {
        self.checked_rows.len().next_power_of_two().ilog2() + LOW_BITS
    }
}

/// Checked public shape shared by the weight scan and logit relation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadPlan {
    vocabulary: Vocabulary,
    checked_rows: usize,
}

impl HeadPlan {
    pub fn new(vocabulary: Vocabulary, checked_rows: usize) -> Result<Self, IrError> {
        if !(1..=MAX_CHECKED).contains(&checked_rows) {
            return Err(invalid("checked row count outside supported window"));
        }
        Ok(Self {
            vocabulary,
            checked_rows,
        })
    }

    /// The same physical vocabulary chunk serves every checked-row tile.
    pub fn tiles(&self) -> impl Iterator<Item = HeadTile> + '_ {
        let size = self.vocabulary.size();
        (0..size).step_by(VOCAB_ROWS).flat_map(move |v| {
            (0..self.checked_rows)
                .step_by(CHECKED_ROWS)
                .map(move |t| HeadTile {
                    checked_rows: t..(t + CHECKED_ROWS).min(self.checked_rows),
                    vocabulary_rows: v..(v + VOCAB_ROWS).min(size),
                })
        })
    }

    /// Visit the raw signed dot products for each physical vocabulary row.
    ///
    /// The source yields `W[v,k]` in row-major order. Each weight serves every
    /// checked hidden row before the next weight is read. Scratch is one i64 per
    /// checked row. Public fixtures may use a smaller hidden width. A full-model
    /// caller establishes the registered width and applies its output conversion before argmax.
    /// The callback can receive earlier rows before a later source or callback error.
    pub fn try_for_each_projection<E: From<IrError>>(
        &self,
        checked_hidden: &[i16],
        width: usize,
        weights: impl IntoIterator<Item = i8>,
        visit: impl FnMut(usize, &[i64]) -> Result<(), E>,
    ) -> Result<(), E> {
        let model_width = match self.vocabulary {
            Vocabulary::Llama3_8B => 4_096,
            Vocabulary::Maverick => 5_120,
        };
        if !(1..=model_width).contains(&width)
            || self.checked_rows.checked_mul(width) != Some(checked_hidden.len())
        {
            return Err(invalid("hidden width or physical checked-row length is invalid").into());
        }
        project_rows(
            self.vocabulary.size(),
            self.checked_rows,
            checked_hidden,
            width,
            weights,
            visit,
        )
    }
}

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidHeadGeometry { reason }
}

fn project_rows<E: From<IrError>>(
    vocab_rows: usize,
    checked_rows: usize,
    hidden: &[i16],
    width: usize,
    weights: impl IntoIterator<Item = i8>,
    mut visit: impl FnMut(usize, &[i64]) -> Result<(), E>,
) -> Result<(), E> {
    let mut weights = weights.into_iter();
    let mut acc = vec![0i64; checked_rows];
    for v in 0..vocab_rows {
        acc.fill(0);
        for k in 0..width {
            let w = i64::from(
                weights
                    .next()
                    .ok_or_else(|| invalid("truncated weight source"))?,
            );
            // The largest supported dot has magnitude <= 5120 * 32768 * 128.
            for (dot, h) in acc.iter_mut().zip(hidden.chunks_exact(width)) {
                *dot += w * i64::from(h[k]);
            }
        }
        visit(v, &acc)?;
    }
    if weights.next().is_some() {
        return Err(invalid("trailing weight data").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{ErrorCode, OboroErrorCode};

    #[test]
    fn projections_reuse_each_weight_across_checked_row_tile_boundary() {
        let width = 3;
        let rows = CHECKED_ROWS + 1;
        let hidden = (0..rows * width)
            .map(|i| (i % 91) as i16 - 37)
            .collect::<Vec<_>>();
        let w = [3i8, -4, 5, i8::MIN, 127, 0];
        let mut reads = 0;
        let mut visits = 0;
        project_rows(
            2,
            rows,
            &hidden,
            width,
            w.into_iter().inspect(|_| reads += 1),
            |v, values| {
                assert_eq!(v, visits);
                visits += 1;
                for (x, &value) in hidden.chunks_exact(width).zip(values) {
                    let t = &w[v * width..(v + 1) * width];
                    let expected = i64::from(x[0]) * i64::from(t[0])
                        + i64::from(x[1]) * i64::from(t[1])
                        + i64::from(x[2]) * i64::from(t[2]);
                    assert_eq!(value, expected);
                }
                Ok::<_, IrError>(())
            },
        )
        .unwrap();
        assert_eq!((reads, visits), (6, 2));
    }

    #[test]
    fn projection_rejects_bad_geometry_and_inexact_weight_length() {
        let v = Vocabulary::Maverick;
        for t in [0, MAX_CHECKED + 1, usize::MAX] {
            assert_eq!(HeadPlan::new(v, t).unwrap_err().code(), ErrorCode::IR_019);
        }
        let plan = HeadPlan::new(v, 1).unwrap();
        for (row, width) in [(&[][..], 0), (&[1][..], 2), (&[][..], usize::MAX)] {
            assert_eq!(
                plan.try_for_each_projection(
                    row,
                    width,
                    std::iter::from_fn(|| panic!("read before shape check")),
                    |_, _| Ok::<_, IrError>(())
                )
                .unwrap_err()
                .code(),
                ErrorCode::IR_019
            );
        }
        for count in [1, 3] {
            assert_eq!(
                project_rows(
                    2,
                    1,
                    &[1],
                    1,
                    std::iter::repeat(0).take(count),
                    |_, _| Ok::<_, IrError>(())
                )
                .unwrap_err()
                .code(),
                ErrorCode::IR_019
            );
        }
    }
}
