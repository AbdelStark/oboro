//! Provisional mask-first encoding for a single Circle coefficient row.
//! The opening budget spans the entire lifetime of this row's randomizers.
//! The caller accounts for all releases made from the same row.

use crate::{checked_odd_r_rand, validate_circle_randomizer_tail, TailError};
use oboro_core::secret::{sample_uniform_m31, EntropyError, EntropySource};
use oboro_core::{ErrorCode, ExtensionField, OboroErrorCode, Redacted, M31};
use std::fmt;

#[derive(Debug)]
#[non_exhaustive]
pub enum MaskPrefixError {
    InvalidGeometry,
    ZeroQueryBudget,
    WrongMessageLength,
    AllocationFailed,
    Tail(TailError),
    Entropy(EntropyError),
}

impl fmt::Display for MaskPrefixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry => {
                f.write_str("invalid mask-prefix message or Circle domain geometry")
            }
            Self::ZeroQueryBudget => f.write_str("mask-prefix opening budget must be positive"),
            Self::WrongMessageLength => {
                f.write_str("logical vector length differs from mask-prefix layout")
            }
            Self::AllocationFailed => f.write_str("mask-prefix row allocation failed"),
            Self::Tail(e) => fmt::Display::fmt(e, f),
            Self::Entropy(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for MaskPrefixError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tail(e) => Some(e),
            Self::Entropy(e) => Some(e),
            _ => None,
        }
    }
}

impl OboroErrorCode for MaskPrefixError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::ZeroQueryBudget => ErrorCode::PCS_003,
            Self::Tail(e) => e.code(),
            Self::Entropy(e) => e.code(),
            _ => ErrorCode::PCS_002,
        }
    }
}

/// Public layout of independent prefix masks, logical message, then zero padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskPrefixLayout {
    message_len: usize,
    mask_len: usize,
    query_budget: usize,
    width: usize,
    log_domain: u32,
}

impl MaskPrefixLayout {
    /// Reserve the least odd mask length covering certification and every epoch.
    pub fn new(
        message_len: usize,
        log_cols: u32,
        log_domain: u32,
        q_cert: usize,
        epochs: usize,
        q_open: usize,
    ) -> Result<Self, MaskPrefixError> {
        if message_len == 0 || log_domain > 30 || log_domain <= log_cols {
            return Err(MaskPrefixError::InvalidGeometry);
        }
        let mask_len = checked_odd_r_rand(q_cert, epochs, q_open).map_err(MaskPrefixError::Tail)?;
        // The helper checked this exact count for overflow before odd rounding.
        let query_budget = q_cert + epochs * q_open;
        if query_budget == 0 {
            return Err(MaskPrefixError::ZeroQueryBudget);
        }
        validate_circle_randomizer_tail(message_len, mask_len, log_cols)
            .map_err(MaskPrefixError::Tail)?;
        Ok(Self {
            message_len,
            mask_len,
            query_budget,
            width: 1 << log_cols,
            log_domain,
        })
    }

    pub fn message_len(&self) -> usize {
        self.message_len
    }
    pub fn mask_len(&self) -> usize {
        self.mask_len
    }
    pub fn query_budget(&self) -> usize {
        self.query_budget
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn log_domain(&self) -> u32 {
        self.log_domain
    }

    /// Fill a fresh, zeroizing coefficient buffer. The perfect uniformity
    /// argument assumes independent uniform entropy words. A seeded CSPRNG
    /// provides a computational guarantee for its expanded stream.
    pub fn encode_row(
        &self,
        message: &[M31],
        entropy: &mut (impl EntropySource + ?Sized),
    ) -> Result<Redacted<Vec<M31>>, MaskPrefixError> {
        let mut row = Redacted::new(self.zero_row(message.len(), M31::ZERO)?);
        let cells = row.expose_secret_mut();
        for mask in &mut cells[..self.mask_len] {
            *mask = sample_uniform_m31(entropy).map_err(MaskPrefixError::Entropy)?;
        }
        cells[self.mask_len..self.mask_len + message.len()].copy_from_slice(message);
        Ok(row)
    }

    /// Translate a logical inner product to the physical row, assigning zero
    /// weight to every mask and padding coefficient.
    pub fn lift_weights<F: ExtensionField>(
        &self,
        logical: &[F],
    ) -> Result<Vec<F>, MaskPrefixError> {
        let mut weights = self.zero_row(logical.len(), F::ZERO)?;
        weights[self.mask_len..self.mask_len + logical.len()].copy_from_slice(logical);
        Ok(weights)
    }

    fn zero_row<T: Copy>(&self, message_len: usize, zero: T) -> Result<Vec<T>, MaskPrefixError> {
        if message_len != self.message_len {
            return Err(MaskPrefixError::WrongMessageLength);
        }
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(self.width)
            .map_err(|_| MaskPrefixError::AllocationFailed)?;
        cells.resize(self.width, zero);
        Ok(cells)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{Ext16M31, M31_PRIME};
    use std::io;

    struct Tape<'a>(&'a [u32]);

    impl EntropySource for Tape<'_> {
        fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError> {
            let (&word, rest) = self
                .0
                .split_first()
                .ok_or(io::ErrorKind::UnexpectedEof)
                .map_err(io::Error::from)?;
            self.0 = rest;
            dst.copy_from_slice(&word.to_le_bytes());
            Ok(())
        }
    }

    #[test]
    fn fresh_masks_reject_noncanonical_words_and_preserve_padding() {
        let layout = MaskPrefixLayout::new(2, 3, 5, 0, 1, 2).unwrap();
        assert_eq!(
            (layout.query_budget(), layout.mask_len(), layout.width()),
            (2, 3, 8)
        );
        let message = [M31::new(1042), M31::new(1043)];
        let mut tape = Tape(&[M31_PRIME, 17, 18, 19, 20, 21, 22]);
        let first = layout.encode_row(&message, &mut tape).unwrap();
        assert_eq!(
            first.expose_secret().as_slice(),
            [17, 18, 19, 1042, 1043, 0, 0, 0].map(M31::new)
        );
        let next = layout.encode_row(&message, &mut tape).unwrap();
        assert_eq!(
            next.expose_secret().as_slice(),
            [20, 21, 22, 1042, 1043, 0, 0, 0].map(M31::new)
        );
        assert!(!format!("{first:?}").contains("1042"));
        let expected = [0, 0, 0, -3, 11, 0, 0, 0].map(Ext16M31::from_i64);
        assert_eq!(layout.lift_weights(&expected[3..5]).unwrap(), expected);
    }

    #[test]
    fn rejects_bad_geometry_and_partial_entropy() {
        for (msg, cols, domain) in [(0, 2, 3), (3, 1, 3), (2, 3, 3), (2, 4, 3), (2, 3, 31)] {
            assert!(MaskPrefixLayout::new(msg, cols, domain, 1, 0, 0).is_err());
        }
        assert!(matches!(
            MaskPrefixLayout::new(1, 2, 3, 0, 0, usize::MAX),
            Err(MaskPrefixError::ZeroQueryBudget)
        ));
        assert!(matches!(
            MaskPrefixLayout::new(1, 2, 3, 0, 2, usize::MAX),
            Err(MaskPrefixError::Tail(TailError::QueryBudgetOverflow))
        ));
        let layout = MaskPrefixLayout::new(1, 2, 3, 0, 1, 3).unwrap();
        let mut short = Tape(&[17]);
        assert!(matches!(
            layout.encode_row(&[], &mut short),
            Err(MaskPrefixError::WrongMessageLength)
        ));
        assert_eq!(short.0, &[17]);
        assert!(matches!(
            layout.encode_row(&[M31::ONE], &mut short),
            Err(MaskPrefixError::Entropy(_))
        ));
        assert!(short.0.is_empty());
    }
}
