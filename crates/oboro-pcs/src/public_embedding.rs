//! Public-token embedding reduction from RFC-0006 §5. The verifier knows the tokens
//! and reads no matrix cells. Successful replay leaves a model opening to authenticate.

mod prover;
pub use prover::prove_public_embedding;

use crate::public_sumcheck::SplitEquality;
use crate::wire::eval_deg2_from_012;
use oboro_core::{
    ArithmeticProfile, ChallengePhase, ErrorCode, Ext12M31, OboroErrorCode, ObroHeader,
    RegimeFlags, Sha512, Transcript512, TranscriptError, Vocabulary,
};
use std::fmt;

/// Independently supplied public model, token sequence, coordinates and output claim.
/// The physical embedding is indexed by (token ID, hidden coordinate). Both
/// axes, and the sequence of 1 through 2²⁰ tokens, have zero extension to their
/// next dyadic size. All Boolean points are listed least-significant coordinate
/// first. Physical hidden width ranges from one to the model width (4,096 for
/// Llama 3.1 8B, 5,120 for Maverick).
#[derive(Clone, Debug)]
pub struct PublicEmbeddingStatement {
    pub model_root: [u8; 64],
    pub vocabulary: Vocabulary,
    pub hidden_width: usize,
    pub tokens: Vec<u32>,
    pub token_point: Vec<Ext12M31>,
    pub hidden_point: Vec<Ext12M31>,
    pub claim: Ext12M31,
}

/// The 17 or 18 degree-two rounds at 0, 1, 2 and the claimed terminal model value.
#[derive(Clone, Debug)]
pub struct PublicEmbeddingProof {
    pub rounds: Vec<[Ext12M31; 3]>,
    pub embedding_value: Ext12M31,
}

/// Logical model opening at (r_v,r_d) under the expected registered geometry.
/// At full Maverick width the logical padded table has 31 variables. The consumer
/// must authenticate the corresponding combination of registered physical sources.
#[must_use = "authenticate this logical embedding evaluation against the trusted model registry"]
#[derive(Debug, PartialEq, Eq)]
pub struct PublicEmbeddingOpening {
    pub model_root: [u8; 64],
    pub vocabulary: Vocabulary,
    pub hidden_width: usize,
    pub r_v: Vec<Ext12M31>,
    pub r_d: Vec<Ext12M31>,
    pub value: Ext12M31,
}

#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub enum PublicEmbeddingError {
    InvalidGeometry,
    InvalidToken,
    ClaimMismatch,
    Transcript(TranscriptError),
}

impl fmt::Display for PublicEmbeddingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry => {
                f.write_str("invalid public embedding dimensions or round count")
            }
            Self::InvalidToken => f.write_str("public token is outside the physical vocabulary"),
            Self::ClaimMismatch => f.write_str("inconsistent public embedding sumcheck claim"),
            Self::Transcript(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PublicEmbeddingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transcript(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TranscriptError> for PublicEmbeddingError {
    fn from(error: TranscriptError) -> Self {
        Self::Transcript(error)
    }
}

impl OboroErrorCode for PublicEmbeddingError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::InvalidGeometry => ErrorCode::IR_017,
            Self::InvalidToken => ErrorCode::MOE_015,
            Self::ClaimMismatch => ErrorCode::VRFY_001,
            Self::Transcript(error) => error.code(),
        }
    }
}

impl PublicEmbeddingStatement {
    fn start(&self) -> Result<Transcript512, PublicEmbeddingError> {
        let max_width = match self.vocabulary {
            Vocabulary::Llama3_8B => 4_096,
            Vocabulary::Maverick => 5_120,
        };
        let tokens = self.tokens.len();
        if !(1..=1 << 20).contains(&tokens)
            || !(1..=max_width).contains(&self.hidden_width)
            || self.token_point.len() != tokens.next_power_of_two().ilog2() as usize
            || self.hidden_point.len() != self.hidden_width.next_power_of_two().ilog2() as usize
        {
            return Err(PublicEmbeddingError::InvalidGeometry);
        }
        let mut token_hash = Sha512::new();
        for &token in &self.tokens {
            if token >= self.vocabulary.size() as u32 {
                return Err(PublicEmbeddingError::InvalidToken);
            }
            token_hash.update(&token.to_le_bytes());
        }
        let mut transcript = Transcript512::new(b"OBRO-public-embedding-v1");
        let flags = RegimeFlags::from_bits_checked(0).expect("public embedding profile");
        let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 0);
        transcript.absorb_wire_header(&header.encode())?;
        transcript.absorb_phase1_root(b"embedding_model", &self.model_root)?;
        transcript.absorb_bytes(
            b"vocab_size",
            &(self.vocabulary.size() as u32).to_le_bytes(),
        )?;
        transcript.absorb_bytes(b"hidden_width", &(self.hidden_width as u32).to_le_bytes())?;
        transcript.absorb_bytes(b"token_count", &(tokens as u32).to_le_bytes())?;
        transcript.absorb_digest(b"public_tokens_le32", &token_hash.finalize())?;
        for &r in &self.token_point {
            transcript.absorb_ext12(b"r_t", r)?;
        }
        for &r in &self.hidden_point {
            transcript.absorb_ext12(b"r_d", r)?;
        }
        transcript.absorb_ext12(b"public_embedding_claim", self.claim)?;
        Ok(transcript)
    }
}

fn advance_round(
    tr: &mut Transcript512,
    index: usize,
    values: [Ext12M31; 3],
    claim: &mut Ext12M31,
) -> Result<Ext12M31, PublicEmbeddingError> {
    if values[0] + values[1] != *claim {
        return Err(PublicEmbeddingError::ClaimMismatch);
    }
    tr.absorb_bytes(b"vocab_sumcheck_round", &[index as u8])?;
    for value in values {
        tr.absorb_ext12(b"degree_two_at_012", value)?;
    }
    let r = tr.squeeze_ext12(ChallengePhase::Sumcheck, b"r_v")?;
    *claim = eval_deg2_from_012(&values, r);
    Ok(r)
}

/// Check the public sumcheck and return its outstanding model evaluation, including
/// when the public token multiplicity evaluates to zero at the terminal point.
pub fn replay_public_embedding(
    statement: &PublicEmbeddingStatement,
    proof: &PublicEmbeddingProof,
) -> Result<PublicEmbeddingOpening, PublicEmbeddingError> {
    if proof.rounds.len() != statement.vocabulary.bits() {
        return Err(PublicEmbeddingError::InvalidGeometry);
    }
    let mut tr = statement.start()?;
    let mut claim = statement.claim;
    let mut r_v = Vec::with_capacity(proof.rounds.len());
    for (index, &values) in proof.rounds.iter().enumerate() {
        r_v.push(advance_round(&mut tr, index, values, &mut claim)?);
    }
    let eq_t = SplitEquality::new(&statement.token_point);
    let eq_v = SplitEquality::new(&r_v);
    let mut multiplicity = Ext12M31::ZERO;
    for (t, &id) in statement.tokens.iter().enumerate() {
        multiplicity += eq_t.at(t) * eq_v.at(id as usize);
    }
    if claim != multiplicity * proof.embedding_value {
        return Err(PublicEmbeddingError::ClaimMismatch);
    }
    Ok(PublicEmbeddingOpening {
        model_root: statement.model_root,
        vocabulary: statement.vocabulary,
        hidden_width: statement.hidden_width,
        r_v,
        r_d: statement.hidden_point.clone(),
        value: proof.embedding_value,
    })
}

#[cfg(test)]
mod tests;
