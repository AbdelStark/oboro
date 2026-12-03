//! Public host evaluation of RFC-0006 §5's three one-hot vocabulary selectors.

use crate::shout::{fill_selector_basis, one_hot_index};
use crate::{MoeError, Vocabulary};
use oboro_core::{check_integer_span, Ext12M31, M31};
use std::fmt;

const RADIX: usize = 64;
const HIGH_STRIDE: usize = RADIX * RADIX;

/// One row per public token, from least to most significant digit. High rows are
/// stored consecutively with width 32 (Llama 3.1 8B) or 64 (Maverick).
/// Each check uses the vocabulary and token sequence supplied independently by its caller.
pub struct VocabShoutD3Witness {
    pub d0: Vec<[M31; RADIX]>,
    pub d1: Vec<[M31; RADIX]>,
    pub d2: Vec<M31>,
}

impl fmt::Debug for VocabShoutD3Witness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VocabShoutD3Witness")
            .finish_non_exhaustive()
    }
}

fn check_tokens(vocabulary: Vocabulary, tokens: &[u32]) -> Result<(), MoeError> {
    if !(1..=vocabulary.shout_max_tokens()).contains(&tokens.len()) {
        return Err(MoeError::InvalidPushforwardGeometry);
    }
    if tokens
        .iter()
        .any(|&token| token as usize >= vocabulary.size())
    {
        return Err(MoeError::TokenOutOfVocabulary);
    }
    Ok(())
}

impl VocabShoutD3Witness {
    /// Encode the real tokens into 160 (8B) or 192 (Maverick) selector cells each.
    pub fn from_tokens(vocabulary: Vocabulary, tokens: &[u32]) -> Result<Self, MoeError> {
        check_tokens(vocabulary, tokens)?;
        let high_width = vocabulary.padded() / HIGH_STRIDE;
        let mut d0 = vec![[M31::ZERO; RADIX]; tokens.len()];
        let mut d1 = vec![[M31::ZERO; RADIX]; tokens.len()];
        let mut d2 = vec![M31::ZERO; tokens.len() * high_width];
        for (t, &token) in tokens.iter().enumerate() {
            let token = token as usize;
            d0[t][token % RADIX] = M31::ONE;
            d1[t][(token / RADIX) % RADIX] = M31::ONE;
            d2[t * high_width + token / HIGH_STRIDE] = M31::ONE;
        }
        Ok(Self { d0, d1, d2 })
    }

    fn visit_checked(
        &self,
        vocabulary: Vocabulary,
        expected_tokens: &[u32],
        mut visit: impl FnMut(usize, usize, usize, usize),
    ) -> Result<(), MoeError> {
        check_tokens(vocabulary, expected_tokens)?;
        let high_width = vocabulary.padded() / HIGH_STRIDE;
        let tokens = expected_tokens.len();
        if self.d0.len() != tokens
            || self.d1.len() != tokens
            || self.d2.len() != tokens * high_width
        {
            return Err(MoeError::InvalidPushforwardGeometry);
        }
        // After the bit and Hamming-weight checks, the largest digit recombination
        // is V_p - 1. Its difference from a real token also fits that static span.
        check_integer_span((vocabulary.padded() - 1) as i128)
            .map_err(|_| MoeError::InvalidVocabSelector)?;
        for (t, &expected) in expected_tokens.iter().enumerate() {
            let low = one_hot_index(&self.d0[t]).ok_or(MoeError::InvalidVocabSelector)?;
            let mid = one_hot_index(&self.d1[t]).ok_or(MoeError::InvalidVocabSelector)?;
            let high_row = &self.d2[t * high_width..(t + 1) * high_width];
            let high = one_hot_index(high_row).ok_or(MoeError::InvalidVocabSelector)?;
            let token = high * HIGH_STRIDE + mid * RADIX + low;
            if token >= vocabulary.size() {
                return Err(MoeError::TokenOutOfVocabulary);
            }
            if token != expected as usize {
                return Err(MoeError::InvalidVocabSelector);
            }
            visit(t, low, mid, high);
        }
        Ok(())
    }

    /// Check the model-specific shape, all one-hot cells, and the complete unpadded IDs.
    pub fn validate(
        &self,
        vocabulary: Vocabulary,
        expected_tokens: &[u32],
    ) -> Result<(), MoeError> {
        self.visit_checked(vocabulary, expected_tokens, |_, _, _, _| {})
    }

    /// Compute the sum of each public token weight times its three selector MLEs.
    /// The point uses six low bits, six middle bits, and five or six high bits,
    /// in least-significant-first order. The caller supplies the weights and point.
    pub fn weighted_selector_mle(
        &self,
        vocabulary: Vocabulary,
        expected_tokens: &[u32],
        token_weights: &[Ext12M31],
        point: &[Ext12M31],
    ) -> Result<Ext12M31, MoeError> {
        if token_weights.len() != expected_tokens.len() || point.len() != vocabulary.bits() {
            return Err(MoeError::InvalidPushforwardGeometry);
        }
        let mut low_basis = [Ext12M31::ZERO; RADIX];
        let mut mid_basis = [Ext12M31::ZERO; RADIX];
        let mut high_basis = [Ext12M31::ZERO; RADIX];
        fill_selector_basis(&point[..6], &mut low_basis);
        fill_selector_basis(&point[6..12], &mut mid_basis);
        fill_selector_basis(
            &point[12..],
            &mut high_basis[..vocabulary.padded() / HIGH_STRIDE],
        );
        let mut sum = Ext12M31::ZERO;
        self.visit_checked(vocabulary, expected_tokens, |t, low, mid, high| {
            sum += token_weights[t] * low_basis[low] * mid_basis[mid] * high_basis[high];
        })?;
        Ok(sum)
    }
}
