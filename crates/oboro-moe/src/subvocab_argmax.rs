//! RFC-0006 §6 public CPU evaluation of the lowest-index argmax over physical vocabulary rows.

use core::fmt;
use oboro_core::{check_integer_span, M31};

use crate::{MoeError, Vocabulary};

const CHUNK_SIZE: usize = 1 << 16;

/// A local winner in a consecutive chunk of up to 65,536 token IDs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SubVocabArgmaxClaim {
    pub chunk_idx: u8,
    pub local_argmax_idx: u16,
    pub local_max_logit: i16,
}

impl fmt::Debug for SubVocabArgmaxClaim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubVocabArgmaxClaim")
            .field("chunk_idx", &self.chunk_idx)
            .finish_non_exhaustive()
    }
}

impl SubVocabArgmaxClaim {
    fn token(self) -> u32 {
        u32::from(self.chunk_idx) * CHUNK_SIZE as u32 + u32::from(self.local_argmax_idx)
    }
}

/// Public local maxima and the comparisons reducing them to a global winner.
#[derive(Clone, PartialEq, Eq)]
pub struct PublicSubVocabArgmax {
    pub chunks: Vec<SubVocabArgmaxClaim>,
    /// Entry `b - 1` is one exactly when chunk `b` beats all preceding chunks strictly.
    pub win_bits: Vec<M31>,
    pub token: u32,
    pub max_logit: i16,
}

impl fmt::Debug for PublicSubVocabArgmax {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublicSubVocabArgmax")
            .field("chunk_count", &self.chunks.len())
            .finish_non_exhaustive()
    }
}

/// Ordered accumulator for one checked position. It retains one winner per chunk.
pub struct SubVocabArgmaxFold {
    vocabulary: Vocabulary,
    seen: usize,
    chunks: Vec<SubVocabArgmaxClaim>,
}

impl fmt::Debug for SubVocabArgmaxFold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubVocabArgmaxFold")
            .field("vocabulary", &self.vocabulary)
            .finish_non_exhaustive()
    }
}

impl SubVocabArgmaxFold {
    pub fn new(vocabulary: Vocabulary) -> Self {
        Self {
            vocabulary,
            seen: 0,
            chunks: Vec::with_capacity(vocabulary.size().div_ceil(CHUNK_SIZE)),
        }
    }

    /// Append the next physical token's signed logit in increasing token-ID order.
    pub fn push(&mut self, logit: i16) -> Result<(), MoeError> {
        if self.seen >= self.vocabulary.size() {
            return Err(MoeError::InvalidSubVocabArgmax);
        }
        let chunk = self.seen / CHUNK_SIZE;
        let local = (self.seen % CHUNK_SIZE) as u16;
        if local == 0 {
            self.chunks.push(SubVocabArgmaxClaim {
                chunk_idx: chunk as u8,
                local_argmax_idx: 0,
                local_max_logit: logit,
            });
        } else if logit > self.chunks[chunk].local_max_logit {
            self.chunks[chunk].local_argmax_idx = local;
            self.chunks[chunk].local_max_logit = logit;
        }
        self.seen += 1;
        Ok(())
    }

    pub fn finish(self) -> Result<PublicSubVocabArgmax, MoeError> {
        if self.seen != self.vocabulary.size() {
            return Err(MoeError::InvalidSubVocabArgmax);
        }
        let mut win_bits = Vec::with_capacity(self.chunks.len() - 1);
        let winner = reduce_chunks(self.vocabulary, &self.chunks, |_, bit| {
            win_bits.push(bit);
            Ok(())
        })?;
        Ok(PublicSubVocabArgmax {
            chunks: self.chunks,
            win_bits,
            token: winner.token(),
            max_logit: winner.local_max_logit,
        })
    }
}

impl PublicSubVocabArgmax {
    /// Consume exactly one signed score per physical token, in token-ID order.
    pub fn from_scores(
        vocabulary: Vocabulary,
        scores: impl IntoIterator<Item = i16>,
    ) -> Result<Self, MoeError> {
        let mut fold = SubVocabArgmaxFold::new(vocabulary);
        for score in scores {
            fold.push(score)?;
        }
        fold.finish()
    }

    /// Check every local winner, including losing chunks, against caller-supplied public scores.
    /// The caller establishes the source and order of those scores.
    pub fn verify_against_scores(
        &self,
        vocabulary: Vocabulary,
        scores: impl IntoIterator<Item = i16>,
    ) -> Result<(), MoeError> {
        if self.win_bits.len() != vocabulary.size().div_ceil(CHUNK_SIZE) - 1 {
            return Err(MoeError::InvalidSubVocabArgmax);
        }
        let winner = reduce_chunks(vocabulary, &self.chunks, |round, expected| {
            let bit = self.win_bits[round];
            if bit * (bit - M31::ONE) != M31::ZERO || bit != expected {
                return Err(MoeError::InvalidSubVocabArgmax);
            }
            Ok(())
        })?;
        check_winner(vocabulary, winner, self.token, self.max_logit)?;
        if Self::from_scores(vocabulary, scores)?.chunks != self.chunks {
            return Err(MoeError::InvalidSubVocabArgmax);
        }
        Ok(())
    }
}

/// Verify the cross-chunk tournament, conditional on correct local winners and local maxima.
/// Use `PublicSubVocabArgmax::verify_against_scores` to establish those local relations on
/// public scores.
pub fn verify_subvocab_argmax_tournament(
    vocab_size: usize,
    chunks: &[SubVocabArgmaxClaim],
    claimed_global_token: u32,
    claimed_global_max: i16,
) -> Result<(), MoeError> {
    let vocabulary = [Vocabulary::Llama3_8B, Vocabulary::Maverick]
        .into_iter()
        .find(|vocabulary| vocabulary.size() == vocab_size)
        .ok_or(MoeError::InvalidSubVocabArgmax)?;
    let winner = reduce_chunks(vocabulary, chunks, |_, _| Ok(()))?;
    check_winner(vocabulary, winner, claimed_global_token, claimed_global_max)
}

fn check_winner(
    vocabulary: Vocabulary,
    winner: SubVocabArgmaxClaim,
    token: u32,
    max_logit: i16,
) -> Result<(), MoeError> {
    if token >= vocabulary.size() as u32 {
        return Err(MoeError::TokenOutOfVocabulary);
    }
    if winner.token() != token || winner.local_max_logit != max_logit {
        return Err(MoeError::InvalidSubVocabArgmax);
    }
    Ok(())
}

fn reduce_chunks(
    vocabulary: Vocabulary,
    chunks: &[SubVocabArgmaxClaim],
    mut visit_comparison: impl FnMut(usize, M31) -> Result<(), MoeError>,
) -> Result<SubVocabArgmaxClaim, MoeError> {
    if chunks.len() != vocabulary.size().div_ceil(CHUNK_SIZE) {
        return Err(MoeError::InvalidSubVocabArgmax);
    }
    check_integer_span(i128::from(i16::MAX) - i128::from(i16::MIN))
        .map_err(|_| MoeError::InvalidSubVocabArgmax)?;
    let mut winner = chunks[0];
    for (index, &candidate) in chunks.iter().enumerate() {
        if usize::from(candidate.chunk_idx) != index {
            return Err(MoeError::InvalidSubVocabArgmax);
        }
        if candidate.token() >= vocabulary.size() as u32 {
            return Err(MoeError::TokenOutOfVocabulary);
        }
        if index > 0 {
            let difference =
                i32::from(candidate.local_max_logit) - i32::from(winner.local_max_logit);
            let take_candidate = difference > 0;
            visit_comparison(index - 1, if take_candidate { M31::ONE } else { M31::ZERO })?;
            if take_candidate {
                winner = candidate;
            }
        }
    }
    Ok(winner)
}
