use crate::{
    verify_obp_bytes, verify_obp_bytes_with_policy, verify_public_fixture_obp_bytes,
    ObmCertificate, ObpProof, PublicStatement, VerifyError, VerifyPolicy, MODEL_MERKLE_SOURCE_ID,
    WITNESS_COMMITTED_ROWS, WITNESS_MERKLE_SOURCE_ID,
};
use oboro_core::{
    ArithmeticProfile, ErrorCode, Ext12M31, OboroErrorCode, ObrmHeader, ObroHeader, RegimeFlags,
    WireError, WireLimits, M31, M31_PRIME, OBRM_MAGIC, OBRO_MAGIC, WIRE_HEADER_LEN,
};
use oboro_pcs::wire::{ObmDecodeMode, PublicMatrixAnchor, Q44DeduplicatedProof};
use oboro_pcs::Q44OpeningBundle;

fn public_statement() -> PublicStatement {
    let mut statement = super::small_domain_statement();
    statement.model.blowup_bits = 2; // N=128, within the mask packing rate.
    statement.model.q_open = 871; // Meets the production numerical thresholds.
    statement
}

fn assert_proof_wire_error(stmt: &PublicStatement, bytes: &[u8], expected: WireError) {
    assert_eq!(
        verify_public_fixture_obp_bytes(stmt, bytes).unwrap_err(),
        VerifyError::Wire(expected.clone())
    );
    assert_eq!(
        ObpProof::from_obp_bytes(bytes, true).unwrap_err(),
        VerifyError::Wire(expected)
    );
}

// A structurally encodable proof provides canonical outer lengths and two Q44
// segments. Parser tests need no witness, valid sumcheck, or prover dependency.
fn structural_proof(stmt: &PublicStatement) -> Vec<u8> {
    let zero = Ext12M31::ZERO;
    let segment = |source_id, rows| Q44OpeningBundle {
        source_id,
        active_rows: rows,
        tree_depth: 7,
        cap_depth: 7,
        frontier_bitmap: vec![1],
        frontier_root_count: 1,
        dedup_siblings: vec![[0; 64]; 7],
        leaf_salts: vec![[0; 64]],
        opened_columns: vec![vec![M31::ZERO; rows as usize]],
    };
    ObpProof {
        header: ObroHeader::new(stmt.model.profile, stmt.model.flags, 0),
        anchor: PublicMatrixAnchor::from_statement(stmt).unwrap(),
        wit_root: [0; 64],
        digit_claims: [zero; 2],
        sumcheck_rounds: vec![[zero; 3]; 4],
        psc_y_poly: [zero; 3],
        delta_ood: zero,
        u1_d0: vec![zero; 32],
        u1_d1: vec![zero; 32],
        u1_model: vec![zero; 32],
        u1_u: vec![zero; 32],
        openings: Q44DeduplicatedProof {
            segments: vec![
                segment(MODEL_MERKLE_SOURCE_ID, stmt.model.total_model_rows() as u32),
                segment(WITNESS_MERKLE_SOURCE_ID, WITNESS_COMMITTED_ROWS as u32),
            ],
        },
    }
    .to_obp_bytes()
    .unwrap()
}

#[test]
fn truncated_headers_report_the_actual_length_for_each_artifact() {
    let stmt = public_statement();
    let proof = ObroHeader::new(stmt.model.profile, stmt.model.flags, 0).encode();
    let model = ObrmHeader::new(stmt.model.profile, stmt.model.flags, 0).encode();
    for len in 0..WIRE_HEADER_LEN {
        let expected = WireError::BufferTooShort { actual: len };
        assert_proof_wire_error(&stmt, &proof[..len], expected.clone());
        assert_eq!(
            ObmCertificate::from_obm_bytes(&model[..len]),
            Err(VerifyError::Wire(expected))
        );
    }
}

#[test]
fn proof_and_model_headers_require_their_own_magic() {
    let stmt = public_statement();
    let proof = ObroHeader::new(stmt.model.profile, stmt.model.flags, 0).encode();
    let model = ObrmHeader::new(stmt.model.profile, stmt.model.flags, 0).encode();
    assert_proof_wire_error(
        &stmt,
        &model,
        WireError::InvalidMagic {
            expected: OBRO_MAGIC,
            actual: OBRM_MAGIC,
        },
    );
    assert_eq!(
        ObmCertificate::from_obm_bytes(&proof),
        Err(VerifyError::Wire(WireError::InvalidMagic {
            expected: OBRM_MAGIC,
            actual: OBRO_MAGIC
        }))
    );
}

#[test]
fn version_profile_flags_and_reserved_byte_report_the_offending_header_value() {
    let stmt = public_statement();
    let proof = ObroHeader::new(stmt.model.profile, stmt.model.flags, 0).encode();
    let model = ObrmHeader::new(stmt.model.profile, stmt.model.flags, 0).encode();
    for (offset, byte, expected) in [
        (4, 0, WireError::UnsupportedVersion { version: 0 }),
        (4, 2, WireError::UnsupportedVersion { version: 2 }),
        (5, 0, WireError::UnknownProfile { profile: 0 }),
        (5, 6, WireError::UnknownProfile { profile: 6 }),
        (5, 0xff, WireError::UnknownProfile { profile: 0xff }),
        (6, 0x10, WireError::InvalidRegimeFlags { flags: 0x10 }),
        (6, 0x89, WireError::InvalidRegimeFlags { flags: 0x89 }),
        (7, 0xa5, WireError::NonZeroReservedByte { byte: 0xa5 }),
    ] {
        let mut bad_proof = proof;
        bad_proof[offset] = byte;
        let mut bad_model = model;
        bad_model[offset] = byte;
        if offset == 7 {
            assert_eq!(expected.code(), ErrorCode::WIRE_006);
        }
        assert_proof_wire_error(&stmt, &bad_proof, expected.clone());
        assert_eq!(
            ObmCertificate::from_obm_bytes(&bad_model),
            Err(VerifyError::Wire(expected))
        );
    }
    let mut public = proof;
    public[6] &= !RegimeFlags::ZK_TV0;
    assert_proof_wire_error(&stmt, &public, WireError::MissingMandatoryZkTv0Flag);
    // A known profile has a distinct statement-binding error at the verifier.
    let mut mismatched = proof;
    mismatched[5] = ArithmeticProfile::ExactCqis16M31Td as u8;
    assert_eq!(
        verify_public_fixture_obp_bytes(&stmt, &mismatched),
        Err(VerifyError::HeaderMismatchWithStatement)
    );
}

#[test]
fn declared_payload_lengths_are_checked_in_both_directions() {
    let stmt = public_statement();
    for declared in [1, 3, u64::MAX] {
        let proof = [
            ObroHeader::new(stmt.model.profile, stmt.model.flags, declared)
                .encode()
                .as_slice(),
            &[0; 2],
        ]
        .concat();
        let model = [
            ObrmHeader::new(stmt.model.profile, stmt.model.flags, declared)
                .encode()
                .as_slice(),
            &[0; 2],
        ]
        .concat();
        let expected = WireError::PayloadLengthMismatch {
            declared,
            actual: 2,
        };
        assert_proof_wire_error(&stmt, &proof, expected.clone());
        assert_eq!(
            ObmCertificate::from_obm_bytes(&model),
            Err(VerifyError::Wire(expected))
        );
    }
}

#[test]
fn trailing_proof_bytes_and_noncanonical_opened_cells_reject_before_authentication() {
    let stmt = public_statement();
    let mut proof = structural_proof(&stmt);
    assert_eq!(
        ObpProof::from_obp_bytes(&proof, true)
            .unwrap()
            .to_obp_bytes()
            .unwrap(),
        proof
    );
    let cell_offset = proof.len() - 4;
    assert_eq!(proof[cell_offset..], [0; 4]);
    proof[cell_offset..].copy_from_slice(&M31_PRIME.to_le_bytes());
    let expected = WireError::NonCanonicalM31 { raw: M31_PRIME };
    assert_eq!(expected.code(), ErrorCode::WIRE_010);
    assert_proof_wire_error(&stmt, &proof, expected);
    proof[cell_offset..].fill(0);
    proof.push(42);
    let payload_len = (proof.len() - WIRE_HEADER_LEN) as u64;
    proof[8..16].copy_from_slice(&payload_len.to_le_bytes());
    assert_proof_wire_error(
        &stmt,
        &proof,
        WireError::TrailingPayloadBytes { remaining: 1 },
    );
}

#[test]
fn caller_limits_include_the_header_and_the_exact_fixture_manifest() {
    let stmt = public_statement();
    let cert_len = stmt.model.to_obm_bytes().unwrap().len();
    assert_eq!(cert_len, ObmCertificate::VERIFIER_MANIFEST_BYTES);
    let header = ObroHeader::new(stmt.model.profile, stmt.model.flags, 0).encode();
    for mut policy in [VerifyPolicy::strict_v1(), VerifyPolicy::public_fixture_v1()] {
        policy.max_obp_bytes = header.len() - 1;
        let err = verify_obp_bytes_with_policy(&stmt, &header, &policy).unwrap_err();
        assert_eq!(err.code(), ErrorCode::WIRE_011);
        assert_eq!(
            err,
            VerifyError::Wire(WireError::PayloadExceedsMaxSize {
                declared: header.len() as u64,
                max_allowed: header.len() - 1
            })
        );
        policy.max_obp_bytes = header.len();
        policy.max_obm_bytes = cert_len - 1;
        assert_eq!(
            verify_obp_bytes_with_policy(&stmt, &header, &policy),
            Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize {
                declared: cert_len as u64,
                max_allowed: cert_len - 1
            }))
        );
    }
    let strict = VerifyPolicy {
        max_obp_bytes: header.len(),
        max_obm_bytes: cert_len,
        ..VerifyPolicy::strict_v1()
    };
    assert_eq!(
        verify_obp_bytes_with_policy(&stmt, &header, &strict),
        Err(VerifyError::ConfidentialProfileUnavailable)
    );
    let public = VerifyPolicy {
        max_obp_bytes: header.len(),
        max_obm_bytes: cert_len,
        ..VerifyPolicy::public_fixture_v1()
    };
    assert_eq!(
        verify_obp_bytes_with_policy(&stmt, &header, &public),
        Err(VerifyError::Wire(WireError::UnexpectedEof {
            needed: 1,
            remaining: 0
        }))
    );
}

#[test]
fn default_proof_and_manifest_limits_use_actual_input_bytes() {
    const PROOF_CAP: usize = 32 * 1024 * 1024;
    const MANIFEST_CAP: usize = 2 * 1024 * 1024;
    let limits = WireLimits::default();
    let stmt = public_statement();
    assert_eq!(
        (limits.max_obp_bytes, limits.max_obm_bytes),
        (PROOF_CAP, MANIFEST_CAP)
    );
    for policy in [VerifyPolicy::strict_v1(), VerifyPolicy::public_fixture_v1()] {
        assert_eq!(
            (policy.max_obp_bytes, policy.max_obm_bytes),
            (PROOF_CAP, MANIFEST_CAP)
        );
    }

    // One allocation serves both artifacts. A missing header cannot mask an exceeded cap.
    let mut bytes = vec![0; PROOF_CAP + 1];
    let expected = WireError::PayloadExceedsMaxSize {
        declared: PROOF_CAP as u64 + 1,
        max_allowed: PROOF_CAP,
    };
    assert_eq!(expected.code(), ErrorCode::WIRE_011);
    assert_proof_wire_error(&stmt, &bytes, expected.clone());
    assert_eq!(
        verify_obp_bytes(&stmt, &bytes),
        Err(VerifyError::Wire(expected))
    );
    assert_eq!(
        verify_obp_bytes(&stmt, &bytes[..PROOF_CAP]),
        Err(VerifyError::ConfidentialProfileUnavailable)
    );

    // The full RFC manifest can reach 2 MiB. The public matrix projection has a smaller fixed schema.
    let expected = WireError::PayloadExceedsMaxSize {
        declared: MANIFEST_CAP as u64 + 1,
        max_allowed: MANIFEST_CAP,
    };
    let canonical =
        |b: &[u8]| oboro_pcs::wire::ObmCertificate::from_obm_bytes(b, ObmDecodeMode::VerifierOnly);
    assert_eq!(canonical(&bytes[..MANIFEST_CAP + 1]), Err(expected));
    assert_eq!(
        ObmCertificate::from_obm_bytes(&bytes[..MANIFEST_CAP + 1]),
        Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize {
            declared: MANIFEST_CAP as u64 + 1,
            max_allowed: ObmCertificate::VERIFIER_MANIFEST_BYTES
        }))
    );
    bytes[..16].copy_from_slice(
        &ObrmHeader::new(
            stmt.model.profile,
            stmt.model.flags,
            (MANIFEST_CAP - WIRE_HEADER_LEN) as u64,
        )
        .encode(),
    );
    bytes[16] = 0xff;
    assert_eq!(
        canonical(&bytes[..MANIFEST_CAP]),
        Err(WireError::UnexpectedSectionId {
            expected: 0,
            actual: 0xff
        })
    );
}
