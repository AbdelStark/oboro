//! Clear arithmetic for RFC-0006 §3's 16-by-8 Shout selectors.

use crate::crossover::MAVERICK_MOE_SHOUT_MAX_T;
use crate::router::{MoeError, NUM_MAVERICK_EXPERTS};
use oboro_core::{check_integer_span, Ext12M31, M31};
use std::fmt;

/// One high-nibble row and one low-three-bit row per public token winner.
/// The caller supplies the expected winners independently at each check.
pub struct ShoutD2Witness {
    pub sel_hi: Vec<[M31; 16]>,
    pub sel_lo: Vec<[M31; 8]>,
}

impl fmt::Debug for ShoutD2Witness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShoutD2Witness").finish_non_exhaustive()
    }
}

fn check_winners(winners: &[usize]) -> Result<(), MoeError> {
    if !(1..=MAVERICK_MOE_SHOUT_MAX_T).contains(&winners.len()) {
        return Err(MoeError::InvalidPushforwardGeometry);
    }
    if let Some(&winner) = winners.iter().find(|&&e| e >= NUM_MAVERICK_EXPERTS) {
        return Err(MoeError::WinnerOutOfRange { winner });
    }
    Ok(())
}

/// Over the prime field b(b-1)=0 has precisely the two roots ZERO and ONE.
/// Check those canonical values and require exactly one set bit.
pub(crate) fn one_hot_index(row: &[M31]) -> Option<usize> {
    let mut selected = None;
    for (index, &bit) in row.iter().enumerate() {
        if bit == M31::ZERO {
            continue;
        }
        if bit != M31::ONE || selected.replace(index).is_some() {
            return None;
        }
    }
    selected
}

// Evaluation for every possible one-hot index. Point[0] addresses the low bit.
pub(crate) fn fill_selector_basis(point: &[Ext12M31], basis: &mut [Ext12M31]) {
    debug_assert_eq!(basis.len(), 1 << point.len());
    basis[0] = Ext12M31::ONE;
    for (bit, &r) in point.iter().enumerate() {
        let half = 1 << bit;
        for i in 0..half {
            let high = basis[i] * r;
            basis[i + half] = high;
            basis[i] -= high;
        }
    }
}

impl ShoutD2Witness {
    /// Build exactly 24 public selector cells per token for the short-window branch.
    pub fn from_winners(winners: &[usize]) -> Result<Self, MoeError> {
        check_winners(winners)?;
        let mut sel_hi = vec![[M31::ZERO; 16]; winners.len()];
        let mut sel_lo = vec![[M31::ZERO; 8]; winners.len()];
        for (t, &winner) in winners.iter().enumerate() {
            sel_hi[t][winner / 8] = M31::ONE;
            sel_lo[t][winner % 8] = M31::ONE;
        }
        Ok(Self { sel_hi, sel_lo })
    }

    fn visit_checked(
        &self,
        expected_winners: &[usize],
        mut visit: impl FnMut(usize, usize),
    ) -> Result<(), MoeError> {
        check_winners(expected_winners)?;
        if self.sel_hi.len() != expected_winners.len()
            || self.sel_lo.len() != expected_winners.len()
        {
            return Err(MoeError::InvalidPushforwardGeometry);
        }
        // After the field booleanity constraint, each row sum is at most 16,
        // and 8*hi + lo and the independent winner are both in 0..=127.
        check_integer_span((NUM_MAVERICK_EXPERTS - 1) as i128)
            .map_err(|_| MoeError::InvalidShoutSelector)?;
        for ((hi, lo), &winner) in self.sel_hi.iter().zip(&self.sel_lo).zip(expected_winners) {
            let hi = one_hot_index(hi).ok_or(MoeError::InvalidShoutSelector)?;
            let lo = one_hot_index(lo).ok_or(MoeError::InvalidShoutSelector)?;
            if 8 * hi + lo != winner {
                return Err(MoeError::InvalidShoutSelector);
            }
            visit(hi, lo);
        }
        Ok(())
    }

    /// Checks every Boolean cell, both Hamming weights and the selected expert index.
    pub fn validate(&self, expected_winners: &[usize]) -> Result<(), MoeError> {
        self.visit_checked(expected_winners, |_, _| {})
    }

    /// Return each checked public token's (high selector MLE, low selector MLE).
    /// The expert point starts with the three low coordinates followed by the four
    /// high coordinates, least-significant bit first within each part.
    pub fn selector_mles(
        &self,
        expected_winners: &[usize],
        expert_point: &[Ext12M31; 7],
    ) -> Result<Vec<(Ext12M31, Ext12M31)>, MoeError> {
        let (lo_point, hi_point) = expert_point.split_at(3);
        let mut lo_basis = [Ext12M31::ZERO; 8];
        let mut hi_basis = [Ext12M31::ZERO; 16];
        fill_selector_basis(lo_point, &mut lo_basis);
        fill_selector_basis(hi_point, &mut hi_basis);
        let mut values = Vec::new();
        self.visit_checked(expected_winners, |hi, lo| {
            values.push((hi_basis[hi], lo_basis[lo]))
        })?;
        Ok(values)
    }

    /// Check all 128 clear pushforward coefficients, then return their selector
    /// evaluation at the supplied expert point. Each public token weight already
    /// includes its token-basis factor and its routed activation at the input point.
    /// The caller is responsible for those inputs and any commitment openings.
    pub fn verify_public_pushforward(
        &self,
        expected_winners: &[usize],
        token_weights: &[Ext12M31],
        expert_point: &[Ext12M31; 7],
        public_pushforward: &[Ext12M31; NUM_MAVERICK_EXPERTS],
    ) -> Result<Ext12M31, MoeError> {
        if token_weights.len() != expected_winners.len() {
            return Err(MoeError::InvalidPushforwardGeometry);
        }
        let selectors = self.selector_mles(expected_winners, expert_point)?;
        let mut coefficients = [Ext12M31::ZERO; NUM_MAVERICK_EXPERTS];
        let mut value = Ext12M31::ZERO;
        for ((&winner, &weight), (hi, lo)) in
            expected_winners.iter().zip(token_weights).zip(selectors)
        {
            coefficients[winner] += weight;
            value += weight * hi * lo;
        }
        if coefficients != *public_pushforward {
            return Err(MoeError::PushforwardResidueMismatch);
        }
        Ok(value)
    }
}
