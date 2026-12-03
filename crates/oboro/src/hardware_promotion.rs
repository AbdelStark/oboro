//! Strict CPU replay of a candidate supplied for hardware qualification.

use oboro_core::{sha512, ErrorCode, OboroErrorCode, WireError, WireLimits};
use oboro_cuda::promotion::{
    CpuReplay, GateAssessment, GateInputs, PromotionGateChecker, WorkloadScope,
};
use oboro_verifier::{verify_obp_bytes, PublicStatement, VerifyError};

/// Identifies the candidate bytes even when strict verification rejects them.
/// A digest alone establishes no binding to hardware counters or workload.
#[derive(Debug)]
pub struct StrictCandidateReplay {
    pub candidate_proof_sha512: [u8; 64],
    pub outcome: Result<(), ErrorCode>,
}

/// Qualification status for the current producer and an optional anchored proof.
pub struct PromotionAttempt {
    pub gates: GateAssessment,
    pub replay: Option<StrictCandidateReplay>,
}

/// Assess the shipped producer. The caller supplies the expected statement from
/// independently trusted state. The public matrix format cannot attest to a
/// complete 8B or Maverick inference run. Missing device observations remain missing.
pub fn assess_hardware_promotion(
    candidate: Option<(&PublicStatement, &[u8])>,
) -> Result<PromotionAttempt, VerifyError> {
    let mut inputs = GateInputs::default();
    let replay = if let Some((statement, proof)) = candidate {
        let cap = WireLimits::default().max_obp_bytes;
        if proof.len() > cap {
            return Err(WireError::PayloadExceedsMaxSize {
                declared: proof.len() as u64,
                max_allowed: cap,
            }
            .into());
        }
        let digest = sha512(proof);
        inputs.expected_proof_sha512 = Some(digest);
        let outcome = match verify_obp_bytes(statement, proof) {
            Ok(report) => {
                inputs.cpu_replay = Some(CpuReplay::StrictAccepted {
                    scope: WorkloadScope::PublicMatrixFixture,
                    proof_sha512: digest,
                    world_b_security_bits: report.pq_qrom_bits,
                });
                Ok(())
            }
            Err(error) => {
                inputs.cpu_replay = Some(CpuReplay::StrictRejected);
                Err(error.code())
            }
        };
        Some(StrictCandidateReplay {
            candidate_proof_sha512: digest,
            outcome,
        })
    } else {
        None
    };
    Ok(PromotionAttempt {
        gates: PromotionGateChecker::assess(&inputs),
        replay,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_cuda::promotion::GateStatus;
    use oboro_verifier::{
        bind_public_matrix_anchor, parse_public_matrix_anchor_json,
        verify_public_fixture_obp_bytes, ObmCertificate,
    };

    #[test]
    fn public_fixture_passes_public_replay_and_fails_strict_qualification() {
        let model = ObmCertificate::from_obm_bytes(include_bytes!(
            "../../../fuzz/corpus/fuzz_obm_decode/demo-manifest"
        ))
        .unwrap();
        let anchor = parse_public_matrix_anchor_json(include_bytes!(
            "../../../fuzz/corpus/fuzz_statement_json/demo-statement.json"
        ))
        .unwrap();
        let stmt = bind_public_matrix_anchor(anchor, model).unwrap();
        let proof = include_bytes!("../../../fuzz/corpus/fuzz_obp_decode/demo-proof");
        assert!(verify_public_fixture_obp_bytes(&stmt, proof).is_ok());
        let assessment = assess_hardware_promotion(Some((&stmt, proof))).unwrap();
        assert_eq!(assessment.gates.cpu_replay, GateStatus::Failed);
        assert_eq!(assessment.gates.gkr_traffic, GateStatus::Missing);
        let replay = assessment.replay.unwrap();
        assert_eq!(replay.candidate_proof_sha512, sha512(proof));
        assert_eq!(replay.outcome, Err(ErrorCode::VRFY_013));
        let empty = assess_hardware_promotion(None).unwrap();
        assert_eq!(empty.gates.cpu_replay, GateStatus::Missing);
        assert!(empty.replay.is_none());
    }
}
