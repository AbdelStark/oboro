//! Two-stage sumcheck for public, pre-folded activation rows and a common signed weight matrix.
//! Successful replay returns a model opening obligation. The caller must authenticate that
//! opening against the independently expected weight commitment and geometry.

mod prover;
pub use prover::prove_public_async;

use crate::wire::{build_eq_table, eval_deg2_from_012};
use oboro_core::{
    ArithmeticProfile, ChallengePhase, ErrorCode, Ext12M31, OboroErrorCode, ObroHeader,
    RegimeFlags, Sha512, Transcript512, TranscriptError,
};
use std::fmt;

/// One independently supplied public activation row, output point and dot-product claim.
#[derive(Clone, Debug)]
pub struct PublicAsyncRequest {
    pub output_point: Vec<Ext12M31>,
    pub activations: Vec<Ext12M31>,
    pub claim: Ext12M31,
}

/// Public relation inputs. The signed matrix is row-major with 2^log_j rows of 2^log_k cells.
/// This CPU reference supports 1–64 requests and 0–14 bits per axis. Independently
/// supplied output points may coincide. All public activation rows are supplied in full.
#[derive(Clone, Debug)]
pub struct PublicAsyncStatement {
    pub weight_root: [u8; 64],
    pub log_j: u8,
    pub log_k: u8,
    pub requests: Vec<PublicAsyncRequest>,
}

/// Public messages of the k-then-j reduction. Each round is [g(0), g(1), g(2)].
#[derive(Clone, Debug)]
pub struct PublicAsyncProof {
    pub rounds: Vec<[Ext12M31; 3]>,
    pub weight_value: Ext12M31,
}

/// Unverified evaluation of the expected committed matrix, with low-order coordinates first.
#[must_use = "the returned model evaluation still requires an authenticated opening"]
#[derive(Debug, PartialEq, Eq)]
pub struct PublicWeightOpening {
    pub weight_root: [u8; 64],
    pub r_j: Vec<Ext12M31>,
    pub r_k: Vec<Ext12M31>,
    pub value: Ext12M31,
}

#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub enum PublicAsyncError {
    InvalidGeometry,
    ClaimMismatch,
    Transcript(TranscriptError),
}

impl fmt::Display for PublicAsyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry => {
                f.write_str("invalid public batch dimensions or message count")
            }
            Self::ClaimMismatch => f.write_str("inconsistent public batch sumcheck claim"),
            Self::Transcript(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PublicAsyncError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transcript(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TranscriptError> for PublicAsyncError {
    fn from(error: TranscriptError) -> Self {
        Self::Transcript(error)
    }
}

impl OboroErrorCode for PublicAsyncError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::InvalidGeometry => ErrorCode::IR_015,
            Self::ClaimMismatch => ErrorCode::VRFY_001,
            Self::Transcript(error) => error.code(),
        }
    }
}

impl PublicAsyncStatement {
    fn start(&self) -> Result<(Transcript512, Vec<Ext12M31>), PublicAsyncError> {
        let batch = self.requests.len();
        if !(1..=64).contains(&batch)
            || self.log_j > 14
            || self.log_k > 14
            || self.requests.iter().any(|request| {
                request.output_point.len() != usize::from(self.log_j)
                    || request.activations.len() != 1usize << self.log_k
            })
        {
            return Err(PublicAsyncError::InvalidGeometry);
        }

        let mut transcript = Transcript512::new(b"OBRO-public-async-contraction-v1");
        let flags = RegimeFlags::from_bits_checked(0).expect("public asynchronous profile");
        let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 0);
        transcript.absorb_wire_header(&header.encode())?;
        transcript.absorb_bytes(b"geometry", &[self.log_j, self.log_k, batch as u8])?;
        transcript.absorb_phase1_root(b"model", &self.weight_root)?;
        for request in &self.requests {
            for &coordinate in &request.output_point {
                transcript.absorb_ext12(b"public_output_coordinate", coordinate)?;
            }
            let mut row = Sha512::new();
            for entry in &request.activations {
                row.update(&entry.to_le_bytes());
            }
            transcript.absorb_digest(b"public_activation_row", &row.finalize())?;
        }
        transcript.begin_typed_claim_batch::<Ext12M31>(batch)?;
        for request in &self.requests {
            transcript.absorb_virtual_claim(b"public_dot_product", request.claim)?;
        }
        let mut eta = Vec::with_capacity(batch);
        eta.push(transcript.squeeze_batch_rlc_challenge(b"eta")?);
        for _ in 1..batch {
            eta.push(transcript.squeeze_ext12(ChallengePhase::Rlc, b"eta")?);
        }
        Ok((transcript, eta))
    }
}

fn advance_round(
    transcript: &mut Transcript512,
    stage: u8,
    index: usize,
    values: [Ext12M31; 3],
) -> Result<Ext12M31, PublicAsyncError> {
    transcript.absorb_bytes(b"public_async_round", &[stage, index as u8])?;
    for value in values {
        transcript.absorb_ext12(b"degree_two_at_012", value)?;
    }
    Ok(transcript.squeeze_ext12(ChallengePhase::Sumcheck, b"coordinate")?)
}

/// Replays the public reduction using the request data alone. The returned obligation
/// must be opened even when the final activation-dependent coefficient vanishes.
pub fn replay_public_async(
    statement: &PublicAsyncStatement,
    proof: &PublicAsyncProof,
) -> Result<PublicWeightOpening, PublicAsyncError> {
    let k_rounds = usize::from(statement.log_k);
    if proof.rounds.len() != k_rounds + usize::from(statement.log_j) {
        return Err(PublicAsyncError::InvalidGeometry);
    }
    let (mut transcript, eta) = statement.start()?;
    let mut running = statement
        .requests
        .iter()
        .zip(&eta)
        .fold(Ext12M31::ZERO, |sum, (request, &e)| sum + e * request.claim);
    let (k_messages, j_messages) = proof.rounds.split_at(k_rounds);
    let mut replay = |stage, messages: &[[Ext12M31; 3]]| -> Result<Vec<_>, PublicAsyncError> {
        let mut point = Vec::with_capacity(messages.len());
        for (index, &values) in messages.iter().enumerate() {
            if values[0] + values[1] != running {
                return Err(PublicAsyncError::ClaimMismatch);
            }
            let r = advance_round(&mut transcript, stage, index, values)?;
            running = eval_deg2_from_012(&values, r);
            point.push(r);
        }
        Ok(point)
    };
    let r_k = replay(0, k_messages)?;
    let r_j = replay(1, j_messages)?;

    let basis_k = build_eq_table(&r_k);
    let mut coefficient = Ext12M31::ZERO;
    for (request, e) in statement.requests.iter().zip(eta) {
        let alpha = request
            .activations
            .iter()
            .zip(&basis_k)
            .fold(Ext12M31::ZERO, |sum, (&a, &basis)| sum + a * basis);
        let eq_j = request
            .output_point
            .iter()
            .zip(&r_j)
            .fold(Ext12M31::ONE, |prod, (&a, &b)| {
                prod * (a * b + (Ext12M31::ONE - a) * (Ext12M31::ONE - b))
            });
        coefficient += e * alpha * eq_j;
    }
    if running != coefficient * proof.weight_value {
        return Err(PublicAsyncError::ClaimMismatch);
    }
    Ok(PublicWeightOpening {
        weight_root: statement.weight_root,
        r_j,
        r_k,
        value: proof.weight_value,
    })
}

#[cfg(test)]
mod tests;
