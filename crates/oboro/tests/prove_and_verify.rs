#![cfg(unix)]

use oboro::core::{sha512, ErrorCode, OboroErrorCode, TranscriptError, WireError, WireLimits};
use oboro::pcs::UdrError;
use oboro::ProverError;
use oboro::{
    commit_model_cached, prove_public_fixture_single_pass, verify_obp_bytes_with_policy,
    verify_public_fixture_obp_bytes, ArithmeticProfile, CertifiedModelArtifact, ObmCertificate,
    PrivateStepWitness, PublicStatement, RegimeFlags, VerifyError, VerifyPolicy,
};

const STRICT_QUERIES: usize = 871;

fn fixture(q_open: usize) -> (CertifiedModelArtifact, PublicStatement, PrivateStepWitness) {
    fixture_with_storage(q_open, RegimeFlags::default_zk_cached())
}

fn fixture_with_storage(
    q_open: usize,
    flags: RegimeFlags,
) -> (CertifiedModelArtifact, PublicStatement, PrivateStepWitness) {
    let rows_j = 8usize;
    let cols_k = 16usize; // >= 3*4 + 2 = 14
    let weights: Vec<i8> = (0..rows_j * cols_k)
        .map(|i| ((i as i32 * 19 - 73).rem_euclid(200) - 100) as i8)
        .collect();

    let commit = if flags.bits() & RegimeFlags::M_CACHED != 0 {
        commit_model_cached
    } else {
        oboro::commit_model_stream
    };
    let model = commit(
        ArithmeticProfile::ExactCqis12M31WorldB,
        flags,
        weights,
        rows_j,
        cols_k,
        5, // C_0 = 32 >= 16 + 9
        2, // b = 2 -> N_0 = 128 (Rate 1/4)
        9, // odd r_rand!
        4, // P = 4 epochs
        q_open,
    )
    .unwrap();

    let obm_bytes = model.certificate.to_obm_bytes().unwrap();
    let parsed_cert = ObmCertificate::from_obm_bytes(&obm_bytes).unwrap();
    assert_eq!(parsed_cert, model.certificate);

    let stmt = PublicStatement {
        model: parsed_cert,
        epoch_index: 0,
        public_io_digest: sha512(b"session-0-prompt-response"),
        world_b_numerator: 347_463,
    };

    let activations: Vec<i16> = (0..cols_k).map(|k| (k as i16) * 311 - 1200).collect();
    let witness = PrivateStepWitness {
        activations_i16: activations,
        moe_router: None,
    };

    (model, stmt, witness)
}

#[test]
fn registered_streamed_weights_verify_with_zero_resident_codeword_columns() {
    let stream = RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0).unwrap();
    let (model, stmt, witness) = fixture_with_storage(STRICT_QUERIES, stream);
    assert!(model.codeword_columns.is_empty());
    assert!(prove_public_fixture_single_pass(&model, &stmt, &witness).is_err());
    let proof = oboro::prove_public_fixture(&model, &stmt, &witness).unwrap();
    let report = verify_public_fixture_obp_bytes(&stmt, &proof).unwrap();
    assert_eq!(report.verified_queries, STRICT_QUERIES);
    assert!(report.pq_qrom_bits >= 128.0);
    assert_eq!(proof[6], stream.bits());

    let mut cached_statement = stmt.clone();
    cached_statement.model.flags = RegimeFlags::default_zk_cached();
    assert_eq!(
        verify_public_fixture_obp_bytes(&cached_statement, &proof).unwrap_err(),
        VerifyError::HeaderMismatchWithStatement,
    );
    let mut relabeled = proof;
    relabeled[6] = cached_statement.model.flags.bits();
    // The independently hashed manifest in Section 0 also binds the storage flag.
    assert_eq!(
        verify_public_fixture_obp_bytes(&cached_statement, &relabeled).unwrap_err(),
        VerifyError::HeaderMismatchWithStatement,
    );
}

#[test]
fn streamed_single_matrix_rejects_a_locally_valid_router_witness() {
    let stream = RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0).unwrap();
    let (model, stmt, mut witness) = fixture_with_storage(STRICT_QUERIES, stream);
    let mut logits = [0; oboro::moe::NUM_MAVERICK_EXPERTS];
    logits[9] = 17;
    oboro::moe::verify_top1_router_tiebreak(&logits, 9, 17).unwrap();
    witness.moe_router = Some(oboro::MoeStepWitness {
        clamped_logits: logits,
        winner_expert: 9,
        max_score: 17,
    });

    let check_router_rejection = |error: ProverError| {
        assert_eq!(error.code(), ErrorCode::PRVR_003);
        assert!(matches!(
            error,
            ProverError::InvalidGeometry {
                reason: "the single-matrix relation cannot verify a router witness"
            }
        ));
    };
    check_router_rejection(oboro::prove_public_fixture(&model, &stmt, &witness).unwrap_err());
    #[cfg(feature = "insecure-test-policy")]
    for prove in [
        oboro::prover::prove_public_fixture_reduced_queries_for_testing,
        oboro::prover::prove_reduced_queries_for_testing,
    ] {
        check_router_rejection(prove(&model, &stmt, &witness).unwrap_err());
    }
    assert!(matches!(
        oboro::prove_single_pass(&model, &stmt, &witness),
        Err(ProverError::ConfidentialProfileUnavailable)
    ));
}

#[test]
fn registration_and_certificate_decode_share_the_single_matrix_geometry() {
    let (model, stmt, witness) = fixture(STRICT_QUERIES);
    for (rows, cols, log_cols, blowup, epochs, reason) in [
        (
            1,
            8,
            5,
            2,
            1,
            "cols_k too small for packed Stele-U + PSC + digit-claim mask coefficients",
        ),
        (
            4,
            16,
            7,
            0,
            1,
            "single-matrix Circle domain must exceed the coefficient row width",
        ),
        (
            1,
            16,
            5,
            2,
            0,
            "single-matrix certificate requires at least one online epoch",
        ),
        (0, 16, 5, 2, 1, "rows_j and cols_k must be powers of two"),
        (2, 15, 5, 2, 1, "rows_j and cols_k must be powers of two"),
        (
            1,
            16,
            5,
            31,
            1,
            "coefficient or Circle domain exceeds supported geometry",
        ),
    ] {
        let cert = ObmCertificate {
            rows_j: rows,
            cols_k: cols,
            log_cols_c: log_cols,
            blowup_bits: blowup,
            epochs_p: epochs,
            ..model.certificate.clone()
        };
        let invalid_stmt = PublicStatement {
            model: cert.clone(),
            ..stmt.clone()
        };
        let expected = VerifyError::MalformedPayload { reason };
        assert_eq!(cert.to_obm_bytes(), Err(expected.clone()));
        assert_eq!(
            verify_public_fixture_obp_bytes(&invalid_stmt, &[]),
            Err(expected)
        );
        let weights = vec![0; rows as usize * cols as usize];
        let result = commit_model_cached(
            cert.profile,
            cert.flags,
            weights,
            rows as usize,
            cols as usize,
            u32::from(log_cols),
            u32::from(blowup),
            cert.r_rand as usize,
            epochs as usize,
            cert.q_open as usize,
        );
        assert!(
            matches!(result, Err(ProverError::InvalidGeometry { reason: got }) if got == reason)
        );
    }
    // A caller can also supply an already constructed empty-epoch certificate.
    let mut broken = model;
    broken.certificate.epochs_p = 0;
    let invalid_stmt = PublicStatement {
        model: broken.certificate.clone(),
        ..stmt
    };
    assert!(matches!(
        prove_public_fixture_single_pass(&broken, &invalid_stmt, &witness),
        Err(ProverError::InvalidGeometry {
            reason: "single-matrix certificate requires at least one online epoch",
        })
    ));
}

#[test]
fn online_prover_rejects_inconsistent_cached_model_dimensions() {
    let (mut model, mut stmt, witness) = fixture(STRICT_QUERIES);
    stmt.epoch_index = stmt.model.epochs_p - 1;
    let check = |model: &CertifiedModelArtifact, stmt: &PublicStatement, expected| {
        assert!(matches!(
            prove_public_fixture_single_pass(model, stmt, &witness),
            Err(ProverError::InvalidGeometry { reason }) if reason == expected
        ));
    };

    let weight = model.weights_s8.pop().unwrap();
    check(&model, &stmt, "weights_s8 length != rows_j * cols_k");
    model.weights_s8.push(weight);

    let row = model.coeff_rows.pop().unwrap();
    check(
        &model,
        &stmt,
        "model coefficient row count differs from certificate",
    );
    model.coeff_rows.push(row);
    // Both a weight row and the final limb of the chosen epoch must be full width.
    for row_index in [0, model.coeff_rows.len() - 1] {
        let word = model.coeff_rows[row_index].pop().unwrap();
        check(
            &model,
            &stmt,
            "model coefficient row width differs from certificate",
        );
        model.coeff_rows[row_index].push(word);
    }

    let column = model.codeword_columns.pop().unwrap();
    check(
        &model,
        &stmt,
        "model codeword column count differs from certificate",
    );
    model.codeword_columns.push(column);

    model.certificate.model_root[0] ^= 1;
    stmt.model.model_root = model.certificate.model_root;
    check(&model, &stmt, "model Merkle root differs from certificate");
    model.certificate.model_root = model.merkle_tree.root();
    stmt.model.model_root = model.certificate.model_root;

    // Make the first opened column short regardless of the fresh query indices.
    for column in &mut model.codeword_columns {
        column.pop();
    }
    check(
        &model,
        &stmt,
        "opened model column height differs from certificate",
    );

    model.merkle_tree = oboro::pcs::SaltedMerkleTree512::build(
        model.merkle_tree.source_id(),
        &model.codeword_columns[..2],
        vec![[0; 64]; 2],
    )
    .unwrap();
    model.certificate.model_root = model.merkle_tree.root();
    stmt.model.model_root = model.certificate.model_root;
    check(
        &model,
        &stmt,
        "model Merkle tree metadata differs from certificate",
    );
}

#[test]
fn unequal_single_matrix_dimensions_and_odd_tails_round_trip() {
    // Includes a single base row (empty row challenge), the minimum packed
    // message width, and the final usable epoch in a second rectangular case.
    for (rows, cols, log_cols, tail, epochs) in [(1usize, 16usize, 5, 1, 1), (4, 32, 6, 31, 2)] {
        let weights = (0..rows * cols).map(|i| (i % 31) as i8 - 15).collect();
        let model = commit_model_cached(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            weights,
            rows,
            cols,
            log_cols,
            2,
            tail,
            epochs,
            1024,
        )
        .unwrap();
        let stmt = PublicStatement {
            model: ObmCertificate::from_obm_bytes(&model.certificate.to_obm_bytes().unwrap())
                .unwrap(),
            epoch_index: epochs as u32 - 1,
            public_io_digest: [0; 64],
            world_b_numerator: 347_463,
        };
        let witness = PrivateStepWitness {
            activations_i16: (0..cols).map(|i| (i * 13) as i16 - 16).collect(),
            moe_router: None,
        };
        let proof = prove_public_fixture_single_pass(&model, &stmt, &witness).unwrap();
        assert_eq!(
            verify_public_fixture_obp_bytes(&stmt, &proof)
                .unwrap()
                .verified_queries,
            1024
        );
    }
}

#[test]
fn repeated_registration_and_proving_draw_fresh_entropy() {
    let (model, stmt, witness) = fixture(STRICT_QUERIES);
    let (_, second_registration, _) = fixture(STRICT_QUERIES);
    assert_ne!(stmt.model.model_root, second_registration.model.model_root);

    let mut next_epoch = stmt.clone();
    next_epoch.epoch_index += 1;
    let first = prove_public_fixture_single_pass(&model, &stmt, &witness).unwrap();
    let second = prove_public_fixture_single_pass(&model, &next_epoch, &witness).unwrap();
    assert!(first != second);
    let witness_root = |bytes| {
        oboro::ObpProof::from_obp_bytes(bytes, true)
            .unwrap()
            .wit_root
    };
    assert_ne!(witness_root(&first), witness_root(&second));
    verify_public_fixture_obp_bytes(&stmt, &first).unwrap();
    verify_public_fixture_obp_bytes(&next_epoch, &second).unwrap();
}

#[test]
fn confidential_defaults_reject_a_valid_public_fixture() {
    use oboro::{prove_single_pass, verify_obp_bytes};

    let (model, stmt, witness) = fixture(STRICT_QUERIES);
    let error = prove_single_pass(&model, &stmt, &witness).unwrap_err();
    assert!(matches!(error, ProverError::ConfidentialProfileUnavailable));
    assert_eq!(error.code(), ErrorCode::VRFY_013);

    let proof = prove_public_fixture_single_pass(&model, &stmt, &witness).unwrap();
    verify_public_fixture_obp_bytes(&stmt, &proof).unwrap();
    let mut stronger = VerifyPolicy::strict_v1();
    stronger.min_pq_qrom_bits = 128.5;
    for result in [
        verify_obp_bytes(&stmt, &proof),
        verify_obp_bytes_with_policy(&stmt, &proof, &VerifyPolicy::strict_v1()),
        verify_obp_bytes_with_policy(&stmt, &proof, &stronger),
    ] {
        let error = result.unwrap_err();
        assert_eq!(error, VerifyError::ConfidentialProfileUnavailable);
        assert_eq!(error.code(), ErrorCode::VRFY_013);
    }

    // Confidential requests also stop before the prover validates witness dimensions.
    let empty_witness = PrivateStepWitness {
        activations_i16: vec![],
        moe_router: None,
    };
    assert!(matches!(
        prove_single_pass(&model, &stmt, &empty_witness),
        Err(ProverError::ConfidentialProfileUnavailable)
    ));
}

#[test]
fn end_to_end_single_pass_obm_obp_prove_and_verify() {
    let (mut model, mut stmt, witness) = fixture(STRICT_QUERIES);
    let obp_bytes = prove_public_fixture_single_pass(&model, &stmt, &witness).unwrap();
    let report = verify_public_fixture_obp_bytes(&stmt, &obp_bytes).unwrap();
    assert!(report.pq_qrom_bits >= 128.5);
    assert_eq!(report.verified_queries, STRICT_QUERIES);

    let public_fixture = VerifyPolicy::public_fixture_v1();
    assert!(public_fixture.require_zk_tv0);
    assert_eq!(public_fixture.min_pq_qrom_bits, 128.0);
    assert_eq!(
        public_fixture.max_obp_bytes,
        WireLimits::default().max_obp_bytes
    );
    assert_eq!(
        public_fixture.max_obm_bytes,
        WireLimits::default().max_obm_bytes
    );

    let mut exact_caps = public_fixture;
    exact_caps.min_pq_qrom_bits = 128.5;
    exact_caps.max_obp_bytes = obp_bytes.len();
    exact_caps.max_obm_bytes = model.certificate.to_obm_bytes().unwrap().len();
    assert_eq!(
        verify_obp_bytes_with_policy(&stmt, &obp_bytes, &exact_caps).unwrap(),
        report
    );
    let mut short_obp = exact_caps;
    short_obp.max_obp_bytes -= 1;
    let mut short_obm = exact_caps;
    short_obm.max_obm_bytes -= 1;
    for (policy, length) in [
        (short_obp, exact_caps.max_obp_bytes),
        (short_obm, exact_caps.max_obm_bytes),
    ] {
        assert_eq!(
            verify_obp_bytes_with_policy(&stmt, &obp_bytes, &policy),
            Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize {
                declared: length as u64,
                max_allowed: length - 1
            }))
        );
    }
    let mut stronger = public_fixture;
    stronger.min_pq_qrom_bits = 160.0;
    let err = verify_obp_bytes_with_policy(&stmt, &obp_bytes, &stronger).unwrap_err();
    assert_eq!(err.code(), ErrorCode::TRAN_004);

    let mut oversized = stmt.clone();
    oversized.model.epochs_p = u32::MAX;
    assert!(matches!(
        verify_public_fixture_obp_bytes(&oversized, &obp_bytes),
        Err(VerifyError::MalformedPayload { .. })
    ));

    // At q=870 the two-table bound is 2*(3/4)^870 + 832/p^12 > 2^-360.
    for q in [870, 360, 6] {
        model.certificate.q_open = q;
        stmt.model.q_open = q;
        let err = prove_public_fixture_single_pass(&model, &stmt, &witness).unwrap_err();
        let verify_err = verify_public_fixture_obp_bytes(&stmt, &obp_bytes).unwrap_err();
        if q == 870 {
            assert!(matches!(
                err,
                ProverError::Udr(UdrError::InsufficientPolicy3Security)
            ));
            assert_eq!(
                verify_err,
                oboro::VerifyError::Udr(UdrError::InsufficientPolicy3Security)
            );
        } else {
            assert_eq!(verify_err.code(), ErrorCode::TRAN_004);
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

#[test]
fn custom_policy_rejects_disabled_tv0_or_an_invalid_security_floor() {
    let (_, stmt, _) = fixture(6);
    let public_fixture = VerifyPolicy::public_fixture_v1();
    for bits in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        127.9,
        // A public-fixture policy still enforces the full numerical thresholds.
        0.0,
    ] {
        let mut policy = public_fixture;
        policy.min_pq_qrom_bits = bits;
        assert!(matches!(
            verify_obp_bytes_with_policy(&stmt, &[], &policy),
            Err(VerifyError::InvalidPolicy { .. })
        ));
    }
    let mut policy = public_fixture;
    policy.require_zk_tv0 = false;
    assert!(matches!(
        verify_obp_bytes_with_policy(&stmt, &[], &policy),
        Err(VerifyError::InvalidPolicy { .. })
    ));
}

#[test]
#[cfg(feature = "insecure-test-policy")]
fn nc13_reduced_query_fixture_requires_explicit_policy_and_authenticates_the_proof() {
    use oboro::pcs::MerkleError;
    use oboro::prover::prove_public_fixture_reduced_queries_for_testing;
    use oboro::{Ext12M31, ObpProof};

    let (model, stmt, witness) = fixture(6);
    let proof = prove_public_fixture_reduced_queries_for_testing(&model, &stmt, &witness).unwrap();
    let policy = VerifyPolicy::insecure_reduced_queries_for_testing();
    let confidential =
        verify_obp_bytes_with_policy(&stmt, &proof, &VerifyPolicy::strict_v1()).unwrap_err();
    assert_eq!(confidential.code(), ErrorCode::VRFY_013);
    assert_eq!(confidential, VerifyError::ConfidentialProfileUnavailable);
    assert_eq!(
        verify_public_fixture_obp_bytes(&stmt, &proof)
            .unwrap_err()
            .code(),
        ErrorCode::TRAN_004
    );
    let report = verify_obp_bytes_with_policy(&stmt, &proof, &policy).unwrap();
    assert_eq!(report.verified_queries, 6);
    assert_eq!(report.proof_bytes, proof.len());
    assert_eq!(report.pq_qrom_bits, 0.0);

    let parsed = ObpProof::from_obp_bytes(&proof, true).unwrap();
    let reject = |tamper: fn(&mut ObpProof)| {
        let mut bad = parsed.clone();
        tamper(&mut bad);
        verify_obp_bytes_with_policy(&stmt, &bad.to_obp_bytes().unwrap(), &policy).unwrap_err()
    };
    assert!(matches!(
        reject(|p| p.sumcheck_rounds[0][0] += Ext12M31::ONE),
        VerifyError::SumcheckRoundConsistencyFailed { round: 0 }
    ));
    assert_eq!(
        reject(|p| p.psc_y_poly[0] += Ext12M31::ONE),
        VerifyError::PscAtZeroCheckFailed
    );
    assert_eq!(
        reject(|p| p.u1_u[0] += Ext12M31::ONE),
        VerifyError::SteleUZeroSumViolated
    );
    assert_eq!(
        reject(|p| p.u1_model[0] += Ext12M31::ONE),
        VerifyError::TerminalPscIdentityFailed
    );
    // Indices are derived locally. The source tag and both authentications still bind the openings.
    let mut relabeled = oboro::pcs::wire::ObpProof::from_obp_bytes(&proof, true).unwrap();
    relabeled.openings.segments[0].source_id += 7;
    let bytes = relabeled.to_obp_bytes().unwrap();
    assert!(verify_obp_bytes_with_policy(&stmt, &bytes, &policy).is_err());
    assert_eq!(
        reject(|p| p.openings.segments[0].leaf_salts[0][0] ^= 1),
        VerifyError::Merkle(MerkleError::RootMismatch)
    );
    assert_eq!(
        reject(|p| p.openings.segments[1].dedup_siblings[0][0] ^= 1),
        VerifyError::Merkle(MerkleError::RootMismatch)
    );
    // A changed coefficient tail still opens the authentic cached columns. Their
    // values must disagree with the new model fold at a sampled Circle point.
    let mut bad_model = model;
    // Shifting every weight row shifts the fold by one independently of r_j.
    for row in &mut bad_model.coeff_rows[..stmt.model.rows_j as usize] {
        row[stmt.model.cols_k as usize] += oboro::M31::ONE;
    }
    let bad_fold =
        prove_public_fixture_reduced_queries_for_testing(&bad_model, &stmt, &witness).unwrap();
    assert!(matches!(
        verify_obp_bytes_with_policy(&stmt, &bad_fold, &policy),
        Err(VerifyError::ModelCodewordConsistencyFailed { .. })
    ));
    let mut wrong_io = stmt.clone();
    wrong_io.public_io_digest[0] ^= 1;
    assert!(matches!(
        verify_obp_bytes_with_policy(&wrong_io, &proof, &policy),
        Err(VerifyError::HeaderMismatchWithStatement)
    ));
    let mut bad_numerator = stmt.clone();
    bad_numerator.world_b_numerator = oboro::core::WORLD_B_MAX_TOTAL_NUMERATOR + 1;
    assert!(matches!(
        verify_obp_bytes_with_policy(&bad_numerator, &proof, &policy),
        Err(VerifyError::Transcript(
            TranscriptError::WorldBBudgetExceeded { .. }
        ))
    ));
    let mut missing_tv0 = proof;
    missing_tv0[6] &= !RegimeFlags::ZK_TV0;
    assert_eq!(
        verify_obp_bytes_with_policy(&stmt, &missing_tv0, &policy),
        Err(VerifyError::Wire(WireError::MissingMandatoryZkTv0Flag))
    );
}

#[test]
fn epoch_store_releases_only_a_completed_public_proof() {
    use oboro::{
        prove_public_fixture_with_epoch_store, EpochBackend, EpochError, EpochLease, EpochStore,
        EpochStorePolicy,
    };
    use std::sync::{
        atomic::{AtomicU32, Ordering},
        Mutex,
    };

    // The durable backend has separate crash tests. Inject a completion failure
    // here to check that the SDK cannot return those proof bytes to its caller.
    #[derive(Default)]
    struct RecordingStore {
        next: AtomicU32,
        published: Mutex<Vec<(u32, [u8; 64])>>,
    }
    impl EpochStore for RecordingStore {
        fn backend(&self) -> EpochBackend {
            EpochBackend::FsWal
        }
        fn reserve_next_epoch(
            &self,
            root: &[u8; 64],
            limit: u32,
        ) -> Result<EpochLease, EpochError> {
            self.reserve_expected_epoch(root, limit, self.next.load(Ordering::SeqCst))
        }
        fn reserve_expected_epoch(
            &self,
            root: &[u8; 64],
            limit: u32,
            epoch_index: u32,
        ) -> Result<EpochLease, EpochError> {
            if self.next.load(Ordering::SeqCst) >= limit {
                return Err(EpochError::EpochBudgetExhausted {
                    generation: 0,
                    max_epochs_p: limit,
                });
            }
            self.next
                .compare_exchange(
                    epoch_index,
                    epoch_index + 1,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .map_err(|_| EpochError::InvalidLease)?;
            Ok(EpochLease {
                model_root: *root,
                generation: 0,
                epoch_index,
                max_epochs_p: limit,
                attestation_token: [0; 64],
            })
        }
        fn commit_epoch_consumed(
            &self,
            lease: &EpochLease,
            digest: &[u8; 64],
        ) -> Result<(), EpochError> {
            if lease.epoch_index == 2 {
                return Err(EpochError::BackendUnavailable {
                    backend: "test",
                    detail: "injected completion failure",
                });
            }
            self.published
                .lock()
                .unwrap()
                .push((lease.epoch_index, *digest));
            Ok(())
        }
    }

    let (model, mut stmt, witness) = fixture(STRICT_QUERIES);
    let store = RecordingStore::default();
    let allow = EpochStorePolicy::AllowLocalEpochWal;
    let prove = |s: &PublicStatement, w: &PrivateStepWitness, policy| {
        prove_public_fixture_with_epoch_store(&model, s, w, &store, policy)
    };
    assert_eq!(
        prove(&stmt, &witness, EpochStorePolicy::default())
            .unwrap_err()
            .code(),
        ErrorCode::EPCH_006
    );
    let mut other = stmt.clone();
    other.model.model_root[0] ^= 1;
    assert_eq!(
        prove(&other, &witness, allow).unwrap_err().code(),
        ErrorCode::EPCH_005
    );
    assert_eq!(store.next.load(Ordering::SeqCst), 0);

    let invalid = PrivateStepWitness {
        activations_i16: vec![],
        moe_router: None,
    };
    assert_eq!(
        prove(&stmt, &invalid, allow).unwrap_err().code(),
        ErrorCode::PRVR_003
    );
    assert_eq!(store.next.load(Ordering::SeqCst), 1);
    // A replay of the failed request cannot consume the next valid reservation.
    assert_eq!(
        prove(&stmt, &witness, allow).unwrap_err().code(),
        ErrorCode::EPCH_005
    );
    stmt.epoch_index = 2;
    assert_eq!(
        prove(&stmt, &witness, allow).unwrap_err().code(),
        ErrorCode::EPCH_005
    );
    assert_eq!(store.next.load(Ordering::SeqCst), 1);
    assert!(store.published.lock().unwrap().is_empty());

    stmt.epoch_index = 1;
    let proof = prove(&stmt, &witness, allow).unwrap();
    verify_public_fixture_obp_bytes(&stmt, &proof).unwrap();
    assert_eq!(&*store.published.lock().unwrap(), &[(1, sha512(&proof))]);
    assert_eq!(
        prove(&stmt, &witness, allow).unwrap_err().code(),
        ErrorCode::EPCH_005
    );
    stmt.epoch_index = 2;
    assert_eq!(
        prove(&stmt, &witness, allow).unwrap_err().code(),
        ErrorCode::EPCH_004
    );
    assert_eq!(
        prove(&stmt, &witness, allow).unwrap_err().code(),
        ErrorCode::EPCH_005
    );
    assert_eq!(store.next.load(Ordering::SeqCst), 3);
    assert_eq!(store.published.lock().unwrap().len(), 1);
}
