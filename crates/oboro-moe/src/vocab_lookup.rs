//! Public multiplicity evaluation for the two RFC-0006 vocabulary lookup regimes.

use crate::pushforward::visit_basis;
use crate::{
    check_public_vocab_logup, select_vocab_lookup_regime, LookupRegime, MoeError,
    VocabShoutD3Witness, Vocabulary,
};
use oboro_core::Ext12M31;

/// Public evidence used to compute m(r_v; r_t) for the embedding reduction.
pub enum PublicVocabularyLookup<'a> {
    Shout(&'a VocabShoutD3Witness),
    MsbLogUp(&'a [Ext12M31]),
}

impl PublicVocabularyLookup<'_> {
    /// Evaluate the vocabulary multiplicity at the supplied point after checking the
    /// evidence selected by the physical vocabulary and public window. All tokens are public.
    pub fn evaluate(
        &self,
        vocabulary: Vocabulary,
        tokens: &[u32],
        token_point: &[Ext12M31],
        vocab_point: &[Ext12M31],
    ) -> Result<Ext12M31, MoeError> {
        if !(1..=1 << 20).contains(&tokens.len())
            || token_point.len() != tokens.len().next_power_of_two().ilog2() as usize
            || vocab_point.len() != vocabulary.bits()
        {
            return Err(MoeError::InvalidPushforwardGeometry);
        }
        let regime = select_vocab_lookup_regime(vocabulary.padded(), tokens.len());
        match (regime, self) {
            (LookupRegime::Shout { .. }, Self::Shout(rows)) => {
                let mut weights = Vec::with_capacity(tokens.len());
                visit_basis(token_point, 0, tokens.len(), Ext12M31::ONE, &mut |_, w| {
                    weights.push(w)
                });
                rows.weighted_selector_mle(vocabulary, tokens, &weights, vocab_point)
            }
            (LookupRegime::WeightedLogUpStar { .. }, Self::MsbLogUp(multiplicities)) => {
                check_public_vocab_logup(vocabulary, tokens, token_point, multiplicities)?;
                let mut value = Ext12M31::ZERO;
                visit_basis(
                    vocab_point,
                    0,
                    vocabulary.size(),
                    Ext12M31::ONE,
                    &mut |v, w| {
                        if multiplicities[v] != Ext12M31::ZERO {
                            value += w * multiplicities[v];
                        }
                    },
                );
                Ok(value)
            }
            _ => Err(MoeError::InvalidPushforwardGeometry),
        }
    }
}
