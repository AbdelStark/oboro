//! Separable sumcheck masks and their Boolean reduction functionals (RFC-0004 §1).

use super::{eval_univariate, MaskLedgerError};
use core::{fmt, mem};
use oboro_core::{Ext12M31, ExtensionField};
use oboro_zeroize::zeroize_with;

/// One sumcheck variable. `degree` is its maximum exponent, so its coefficient width is `degree + 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundFunctional<F: ExtensionField> {
    /// Sum over both Boolean endpoints, with companion polynomial `X`.
    Plain { degree: usize },
    /// Equality-weighted sum `(1 - z) g(0) + z g(1)`, with constant companion `1`.
    Equality { z: F, degree: usize },
    /// Evaluate at zero, with constant companion `1`.
    AtZero { degree: usize },
}

impl<F: ExtensionField> RoundFunctional<F> {
    /// Maximum exponent admitted in the round polynomial.
    pub fn degree(self) -> usize {
        match self {
            Self::Plain { degree } | Self::Equality { degree, .. } | Self::AtZero { degree } => {
                degree
            }
        }
    }

    /// Apply the linear functional to coefficients in ascending order of exponent.
    pub fn apply(self, coefficients: &[F]) -> F {
        let constant = coefficients.first().copied().unwrap_or(F::ZERO);
        let at_one = coefficients.iter().copied().fold(F::ZERO, |a, b| a + b);
        match self {
            Self::Plain { .. } => constant + at_one,
            Self::Equality { z, .. } => constant + z * (at_one - constant),
            Self::AtZero { .. } => constant,
        }
    }

    fn companion_index(self) -> usize {
        usize::from(matches!(self, Self::Plain { .. }))
    }

    fn companion_at(self, x: F) -> F {
        match self {
            Self::Plain { .. } => x,
            _ => F::ONE,
        }
    }

    fn apply_constant(self, value: F) -> F {
        match self {
            Self::Plain { .. } => value + value,
            _ => value,
        }
    }
}

/// The polynomial `U = Σ_i w_i(X_i) Π_{j>i} ψ_j(X_j)` stored as univariate coefficient rows.
/// Interior constants are fixed to zero. A homogeneous mask additionally has total functional zero.
/// This type owns the coefficients and scrubs them on drop, including constructor failure paths.
pub struct SteleUMask<F: ExtensionField = Ext12M31> {
    functionals: Vec<RoundFunctional<F>>,
    round_polys: Vec<Vec<F>>,
}

impl<F: ExtensionField> fmt::Debug for SteleUMask<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SteleUMask")
            .field("round_polys", &"<REDACTED>")
            .finish()
    }
}

impl<F: ExtensionField> Drop for SteleUMask<F> {
    fn drop(&mut self) {
        for poly in &mut self.round_polys {
            zeroize_with(poly, F::ZERO);
        }
    }
}

fn invalid(reason: &'static str) -> MaskLedgerError {
    MaskLedgerError::InvalidMaskGeometry { reason }
}

impl<F: ExtensionField> SteleUMask<F> {
    /// Number of unrestricted coefficients after fixing the interior constants.
    /// Input values are **widths**, including the constant slot, so width 3 means degree 2.
    /// A fixed initial claim removes one further scalar.
    ///
    /// # Panics
    /// Panics for empty input, a width below three, or a sum exceeding `usize`.
    pub fn required_scalars(widths: &[usize]) -> usize {
        assert!(!widths.is_empty(), "a mask requires at least one round");
        widths.iter().fold(1usize, |count, &width| {
            assert!(width >= 3, "a mask requires degree at least two");
            count
                .checked_add(width - 1)
                .expect("Stele-U scalar count overflow")
        })
    }

    /// Check the packing-rate floor when placing fold masks in a committed row.
    pub fn validate_packing(mask_log_n: u32) -> Result<(), MaskLedgerError> {
        if mask_log_n < 7 {
            Err(MaskLedgerError::MaskCodeRateTooHigh {
                mask_log_n,
                min_required: 7,
            })
        } else {
            Ok(())
        }
    }

    /// Build an all-Plain mask from ascending coefficient rows of width at least three.
    pub fn new_checked(round_polys: Vec<Vec<F>>) -> Result<Self, MaskLedgerError> {
        let functionals = round_polys
            .iter()
            .map(|p| RoundFunctional::Plain {
                degree: p.len().saturating_sub(1),
            })
            .collect();
        Self::with_functionals(functionals, round_polys)
    }

    /// Build an unrestricted mask with the given functionals, exact widths, and zero interior constants.
    pub fn with_functionals(
        functionals: Vec<RoundFunctional<F>>,
        round_polys: Vec<Vec<F>>,
    ) -> Result<Self, MaskLedgerError> {
        let mask = Self {
            functionals,
            round_polys,
        };
        let k = mask.functionals.len();
        if k == 0 || mask.round_polys.len() != k {
            return Err(invalid(
                "Stele-U requires one polynomial per round and at least one round",
            ));
        }
        for (i, (&f, poly)) in mask.functionals.iter().zip(&mask.round_polys).enumerate() {
            if f.degree() < 2 || f.degree().checked_add(1) != Some(poly.len()) {
                return Err(invalid(
                    "Stele-U coefficient width must match the declared degree of at least two",
                ));
            }
            if i + 1 < k && poly[0] != F::ZERO {
                return Err(MaskLedgerError::NonZeroInteriorConstantTerm { round: i });
            }
        }
        Ok(mask)
    }

    /// Parametrize the whole zero-claim subspace with exactly `sum(degree)` independent scalars.
    /// Callers sample these uniformly for each private mask. Fill order is ascending round, then
    /// exponent, skipping the interior constants and the coefficient fixed by the claim.
    pub fn homogeneous(
        functionals: Vec<RoundFunctional<F>>,
        free_scalars: &[F],
    ) -> Result<Self, MaskLedgerError> {
        let k = functionals.len();
        let count = functionals.iter().try_fold(0usize, |count, f| {
            let degree = f.degree();
            if degree < 2 || degree == usize::MAX {
                return None;
            }
            count.checked_add(degree)
        });
        if k == 0 || count != Some(free_scalars.len()) {
            return Err(invalid(
                "Stele-U requires one free scalar per degree in its homogeneous subspace",
            ));
        }
        // Earlier Equality/AtZero rounds have phi(1) = 1. Thus the first Plain linear
        // coefficient has total functional 1. Without a Plain round, the last constant does.
        let pivot = functionals
            .iter()
            .position(|f| matches!(f, RoundFunctional::Plain { .. }))
            .map_or((k - 1, 0), |i| (i, 1));
        let mut mask = Self {
            functionals,
            round_polys: Vec::with_capacity(k),
        };
        let mut free = free_scalars.iter();
        for (i, f) in mask.functionals.iter().enumerate() {
            let mut poly = vec![F::ZERO; f.degree() + 1];
            let first = usize::from(i + 1 < k);
            for (j, c) in poly.iter_mut().enumerate().skip(first) {
                if (i, j) != pivot {
                    *c = *free.next().expect("validated free scalar count");
                }
            }
            mask.round_polys.push(poly);
        }
        mask.round_polys[pivot.0][pivot.1] = -mask.total_hypercube_sum();
        Ok(mask)
    }

    /// Return the public degree schedule and bound equality challenges.
    pub fn functionals(&self) -> &[RoundFunctional<F>] {
        &self.functionals
    }

    /// Borrow coefficients from the mask owner for commitment packing or arithmetic.
    pub fn round_polys(&self) -> &[Vec<F>] {
        &self.round_polys
    }

    pub(super) fn take(&mut self) -> Self {
        Self {
            functionals: mem::take(&mut self.functionals),
            round_polys: mem::take(&mut self.round_polys),
        }
    }

    /// Reject a mask outside the homogeneous subspace required for a zero-claim or OOD mask.
    pub fn validate_homogeneous(&self) -> Result<(), MaskLedgerError> {
        if self.total_hypercube_sum() == F::ZERO {
            Ok(())
        } else {
            Err(invalid("Stele-U mask must have total functional zero"))
        }
    }

    /// Total Boolean functional (the ordinary hypercube sum when all rounds are Plain).
    pub fn total_hypercube_sum(&self) -> F {
        self.suffix_total(0)
    }

    // Integrating a suffix adds its first row and applies phi(1) to the remaining
    // constant. For Plain rows this weights successive local sums by 1, 2, 4, ... .
    fn suffix_total(&self, start: usize) -> F {
        self.functionals[start..]
            .iter()
            .zip(&self.round_polys[start..])
            .rev()
            .fold(F::ZERO, |s, (&f, w)| f.apply(w) + f.apply_constant(s))
    }

    fn eval_prefix(&self, r: &[F]) -> F {
        self.functionals
            .iter()
            .zip(&self.round_polys)
            .zip(r)
            .fold(F::ZERO, |acc, ((&f, w), &x)| {
                let w_at_x = eval_univariate(w, x);
                acc * f.companion_at(x) + w_at_x
            })
    }

    /// Mask round after fixing the supplied prefix. Returns ascending polynomial coefficients.
    /// The caller owns the returned secret coefficients and their erasure obligation.
    ///
    /// # Panics
    /// Panics when `round` exceeds the last round or `prev_challenges.len() != round`.
    pub fn round_univariate(&self, round: usize, prev_challenges: &[F]) -> Vec<F> {
        assert_eq!(round, prev_challenges.len());
        let mut g = self.round_polys[round].clone();
        g[self.functionals[round].companion_index()] += self.eval_prefix(prev_challenges);
        g[0] += self.suffix_total(round + 1);
        g
    }

    /// Evaluate the multivariate mask at a point with one coordinate per round.
    ///
    /// # Panics
    /// Panics if the number of coordinates differs from the round count.
    pub fn eval_full(&self, r: &[F]) -> F {
        assert_eq!(r.len(), self.functionals.len());
        self.eval_prefix(r)
    }
}
