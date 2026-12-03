use oboro::core::{sha512, TranscriptError};
use oboro::pcs::UdrError;
use oboro::ProverError;
use oboro::{
    commit_model_cached, prove_single_pass, verify_obp_bytes, ArithmeticProfile, ObmCertificate,
    PrivateStepWitness, PublicStatement, RegimeFlags,
};

#[test]
fn end_to_end_single_pass_obm_obp_prove_and_verify() {
    let rows_j = 8usize;
    let cols_k = 16usize; // >= 3*4 + 2 = 14
    let weights: Vec<i8> = (0..rows_j * cols_k)
        .map(|i| ((i as i32 * 19 - 73).rem_euclid(200) - 100) as i8)
        .collect();

    let mut model = commit_model_cached(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::default_zk_cached(),
        weights,
        rows_j,
        cols_k,
        5,   // C_0 = 32 >= 16 + 9
        2,   // b = 2 -> N_0 = 128 (Rate 1/4)
        9,   // odd r_rand!
        4,   // P = 4 epochs
        360, // Policy 3 D/3 UDR 360-bit q_open at Rate 1/4!
        [0x11; 32],
    )
    .unwrap();

    let obm_bytes = model.certificate.to_obm_bytes();
    let parsed_cert = ObmCertificate::from_obm_bytes(&obm_bytes).unwrap();
    assert_eq!(parsed_cert, model.certificate);

    let mut stmt = PublicStatement {
        model: parsed_cert,
        epoch_index: 0,
        public_io_digest: sha512(b"session-0-prompt-response"),
        world_b_numerator: 347_463,
    };

    let activations: Vec<i16> = (0..cols_k).map(|k| (k as i16) * 311 - 1200).collect();
    let witness = PrivateStepWitness {
        activations_i16: activations,
        moe_router: None,
        csprng_seed: [0x22; 32],
    };

    let obp_bytes = prove_single_pass(&model, &stmt, &witness).unwrap();
    let report = verify_obp_bytes(&stmt, &obp_bytes).unwrap();
    assert!(report.pq_qrom_bits >= 128.5);
    assert_eq!(report.verified_queries, 360);

    // At this code rate q=352 clears the aggregate budget but misses 360-bit PCS.
    for q in [352, 6] {
        model.certificate.q_open = q;
        stmt.model.q_open = q;
        let err = prove_single_pass(&model, &stmt, &witness).unwrap_err();
        let verify_err = verify_obp_bytes(&stmt, &obp_bytes).unwrap_err();
        if q == 352 {
            assert!(matches!(
                err,
                ProverError::Udr(UdrError::InsufficientPolicy3Security)
            ));
            assert_eq!(
                verify_err,
                oboro::VerifyError::Udr(UdrError::InsufficientPolicy3Security)
            );
        } else {
            assert!(matches!(
                err,
                ProverError::Transcript(TranscriptError::InsufficientPqQromSecurity { .. })
            ));
            assert!(matches!(
                verify_err,
                oboro::VerifyError::Transcript(TranscriptError::InsufficientPqQromSecurity { .. })
            ));
        }
    }
}
