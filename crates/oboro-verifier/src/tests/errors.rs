use crate::VerifyError;
use oboro_core::{OboroErrorCode, TranscriptError, WireError};
use oboro_pcs::{CircleError, MaskLedgerError, MerkleError, TailError, UdrError};
use std::error::Error;

fn leaf(error: VerifyError, code: &str) {
    assert_eq!(error.error_code(), code);
    assert!(error.source().is_none());
}

fn wrapped<E>(inner: E, code: &str)
where
    E: Error + Clone + PartialEq + 'static,
    VerifyError: From<E>,
{
    let error = VerifyError::from(inner.clone());
    assert_eq!(error.error_code(), code);
    let cause = error.source().unwrap().downcast_ref::<E>().unwrap();
    assert_eq!(cause, &inner);
    assert!(cause.source().is_none());
}

// Give each public variant a separately runnable regression test.
macro_rules! cases {
    ($check:ident; $( $name:ident: $error:expr => $code:literal; )+) => {
        $(
            #[test]
            fn $name() {
                $check($error, $code);
            }
        )+
    };
}

cases!(leaf;
    invalid_policy: VerifyError::InvalidPolicy { reason: "invalid security floor" } => "OBR-VRFY-011";
    confidential_profile_unavailable: VerifyError::ConfidentialProfileUnavailable => "OBR-VRFY-013";
    header_mismatch_with_statement: VerifyError::HeaderMismatchWithStatement => "OBR-VRFY-008";
    epoch_out_of_bounds: VerifyError::EpochOutOfBounds { epoch: 5, max_epochs: 4 } => "OBR-VRFY-009";
    malformed_payload: VerifyError::MalformedPayload { reason: "inconsistent dimensions" } => "OBR-WIRE-009";
    sumcheck_round_consistency_failed: VerifyError::SumcheckRoundConsistencyFailed { round: 2 } => "OBR-VRFY-001";
    psc_at_zero_check_failed: VerifyError::PscAtZeroCheckFailed => "OBR-VRFY-002";
    stele_u_zero_sum_violated: VerifyError::SteleUZeroSumViolated => "OBR-MASK-005";
    terminal_psc_identity_failed: VerifyError::TerminalPscIdentityFailed => "OBR-VRFY-003";
    u1_coefficient_value_mismatch: VerifyError::U1CoefficientValueMismatch => "OBR-VRFY-004";
    query_index_mismatch: VerifyError::QueryIndexMismatch { slot: 1, expected: 4, actual: 3 } => "OBR-VRFY-005";
    model_codeword_consistency_failed: VerifyError::ModelCodewordConsistencyFailed { query_index: 7 } => "OBR-VRFY-006";
    witness_codeword_consistency_failed: VerifyError::WitnessCodewordConsistencyFailed { query_index: 7 } => "OBR-VRFY-007";
);

cases!(wrapped;
    wire: WireError::NonCanonicalM31 { raw: 0x7fff_ffff } => "OBR-WIRE-010";
    transcript: TranscriptError::PrematureBatchRlcSqueeze { remaining: 1 } => "OBR-TRAN-006";
    tail: TailError::EvenCircleTailRankCollapse { r_rand: 2 } => "OBR-PCS-004";
    circle: CircleError::InvalidSubgroupLogOrder { log_order: 32 } => "OBR-PCS-002";
    merkle: MerkleError::Q44SiblingCountMismatch { expected: 3, actual: 4 } => "OBR-PCS-008";
    udr: UdrError::InsufficientPolicy3Security => "OBR-PCS-006";
);

#[test]
fn mask_ledger() {
    let cause = MerkleError::RootMismatch;
    let ledger = MaskLedgerError::Merkle(cause.clone());
    let error = VerifyError::from(ledger.clone());
    assert_eq!(error.error_code(), "OBR-PCS-005");
    let source = error
        .source()
        .unwrap()
        .downcast_ref::<MaskLedgerError>()
        .unwrap();
    assert_eq!(source, &ledger);
    let root = source
        .source()
        .unwrap()
        .downcast_ref::<MerkleError>()
        .unwrap();
    assert_eq!(root, &cause);
    assert!(root.source().is_none());
}
