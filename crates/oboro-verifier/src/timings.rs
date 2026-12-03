//! CPU phase measurements for independently anchored public matrix fixtures.

use crate::{verify_with_phases, PublicStatement, VerificationReport, VerifyError, VerifyPolicy};
use std::time::{Duration, Instant};

pub(super) enum CompletedPhase {
    PreflightAndDecode,
    TranscriptAndSumcheck,
    Merkle,
    ColumnChecks,
}

/// Wall-clock intervals from one successful verification of public inputs.
#[derive(Debug, Default)]
pub struct PublicFixtureTimings {
    /// Policy, geometry, soundness budget, canonical decode and anchor checks.
    pub preflight_and_decode: Duration,
    /// Fiat–Shamir replay, sumcheck, terminal identities and query draws.
    pub transcript_and_sumcheck: Duration,
    /// Checking the opened model and witness columns against their Merkle roots.
    pub merkle: Duration,
    /// Authenticated column algebra, including Circle evaluations.
    pub column_checks: Duration,
    /// Entire verifier call including destruction of parsed proof scratch.
    pub total: Duration,
}

/// Run the ordinary public fixture verifier once with phase timers. Every timing
/// belongs to the same successful run. This API accepts publicly disclosed inputs.
pub fn measure_public_fixture_verification(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
) -> Result<(VerificationReport, PublicFixtureTimings), VerifyError> {
    let policy = VerifyPolicy::public_fixture_v1();
    let mut times = PublicFixtureTimings::default();
    let start = Instant::now();
    let mut previous = start;
    let report = verify_with_phases(
        stmt,
        proof_bytes,
        &policy,
        cfg!(feature = "parallel-q44"),
        |phase| {
            let now = Instant::now();
            let elapsed = now.duration_since(previous);
            previous = now;
            match phase {
                CompletedPhase::PreflightAndDecode => times.preflight_and_decode = elapsed,
                CompletedPhase::TranscriptAndSumcheck => times.transcript_and_sumcheck = elapsed,
                CompletedPhase::Merkle => times.merkle = elapsed,
                CompletedPhase::ColumnChecks => times.column_checks = elapsed,
            }
        },
    )?;
    times.total = start.elapsed();
    Ok((report, times))
}
