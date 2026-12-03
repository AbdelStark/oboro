use crate::ProverError;
use oboro_core::Redacted;

/// Owns the serving process's signed inputs and raw integer projection outputs.
/// Borrowing the buffers for in-process checks preserves their wiping owner.
#[derive(Debug)]
pub struct ExactRequestTrace {
    activations: Redacted<Vec<i16>>,
    logits: Redacted<Vec<i64>>,
    winner: Redacted<u32>,
}

impl ExactRequestTrace {
    pub fn new(activations: Vec<i16>, logits: Vec<i64>, winner: u32) -> Self {
        Self {
            activations: Redacted::new(activations),
            logits: Redacted::new(logits),
            winner: Redacted::new(winner),
        }
    }

    pub fn activations(&self) -> &[i16] {
        self.activations.expose_secret()
    }
    pub fn logits(&self) -> &[i64] {
        self.logits.expose_secret()
    }
    pub fn winner(&self) -> u32 {
        *self.winner.expose_secret()
    }
}

pub(super) fn check_request(
    rows: usize,
    cols: usize,
    weights: &[i8],
    input: &[i16],
    trace: &ExactRequestTrace,
) -> Result<(), ProverError> {
    if input.len() != cols || trace.activations() != input || trace.logits().len() != rows {
        return Err(ProverError::ServingDriftDetected);
    }
    let mut best = i64::MIN;
    let mut winner = 0;
    for (index, (row, &served)) in weights.chunks_exact(cols).zip(trace.logits()).enumerate() {
        // The entire signed integer dot has magnitude <= 16384 * 32768 * 128.
        let score: i64 = row
            .iter()
            .zip(input)
            .map(|(&w, &a)| i64::from(w) * i64::from(a))
            .sum();
        if score != served {
            return Err(ProverError::ServingDriftDetected);
        }
        if score > best {
            winner = index as u32;
            best = score;
        }
    }
    if trace.winner() != winner {
        return Err(ProverError::ServingDriftDetected);
    }
    Ok(())
}
