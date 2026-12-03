//! Offline replay of the committed decoder corpus, including the public fixture's full verifier.
use oboro_core::{sha512, ErrorCode, OboroErrorCode, WireCursor, WireError, WireLimits};
use oboro_pcs::{
    wire::{ObmCertificate, ObmDecodeMode, ObpProof, ProofStatement},
    MerkleError, Q44OpeningBundle, Q44SegmentGeometry,
};
use oboro_verifier::{
    bind_public_matrix_anchor, encode_public_matrix_statement_json,
    parse_public_matrix_anchor_json, verify_obp_bytes, verify_public_fixture_obp_bytes,
    PublicStatement, VerifyError,
};

macro_rules! corpus {
    ($path:literal) => {
        include_bytes!(concat!("../../../fuzz/corpus/", $path)).as_slice()
    };
}

const GOLDEN_MODEL: &[u8] = corpus!("fuzz_obm_decode/demo-manifest");
const GOLDEN_STATEMENT: &[u8] = corpus!("fuzz_statement_json/demo-statement.json");
const GOLDEN_PROOF: &[u8] = corpus!("fuzz_obp_decode/demo-proof");

fn expected_public_matrix() -> PublicStatement {
    let model = oboro_verifier::ObmCertificate::from_obm_bytes(GOLDEN_MODEL).unwrap();
    let anchor = parse_public_matrix_anchor_json(GOLDEN_STATEMENT).unwrap();
    bind_public_matrix_anchor(anchor, model).unwrap()
}

fn assert_v1_sections(bytes: &[u8], flags: &[u8]) {
    let mut payload = WireCursor::new(&bytes[16..]);
    for (id, &expected_flags) in flags.iter().enumerate() {
        let (actual, _) = payload
            .read_section_allowing_flags(id as u8, expected_flags)
            .unwrap();
        assert_eq!(actual, expected_flags, "section {id}");
    }
    payload.ensure_empty(None).unwrap();
}

#[test]
fn golden_v1_public_matrix_bytes_and_verifier_outcomes() {
    // SHA-512 of the committed public assets at 62faa50e4e6111191d64ffa86d9c9b7795a34b93.
    // These are independent release-test inputs. No registration or prover runs here.
    for (bytes, expected) in [
        (
            GOLDEN_MODEL,
            concat!(
                "001fef4c45e54eaa7601bf149a70ca31bc65e5b358150c3629ef77794d4683d94",
                "417defeda87a0baac7fc1cb9c61adf6f38ddc1ef7ab67380b4dc7ca25f47a34"
            ),
        ),
        (
            GOLDEN_STATEMENT,
            concat!(
                "9abf3f7dc005c45024d1e13202cb3deedf7b75cf0d4c5fcde4af65ec6d3fc9e",
                "0343da319ac648a138cb8051c6918a5688f649a88f37b8b0525cd2c993c8b1c28"
            ),
        ),
        (
            GOLDEN_PROOF,
            concat!(
                "0e43a7a89f5e964c1eb2cb19f0cab5cf7586c71ad62b0036405ad08d0ed2d730",
                "0153021245d28bf65a982c5518cc840c469f66cd6dcd47cce64618a6620b1daf"
            ),
        ),
    ] {
        let digest: String = sha512(bytes).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(digest, expected);
    }
    // Wire V1, ExactCqis12M31WorldB, ZK_TV0 and M_CACHED flags, zero reserved.
    assert_eq!(&GOLDEN_MODEL[..8], b"OBRM\x01\x01\x09\x00");
    assert_eq!(&GOLDEN_PROOF[..8], b"OBRO\x01\x01\x09\x00");
    assert_v1_sections(GOLDEN_MODEL, &[0, 0]);
    assert_v1_sections(GOLDEN_PROOF, &[1, 0, 0, 0, 0, 0]);

    for mode in [ObmDecodeMode::VerifierOnly, ObmDecodeMode::ProverFull] {
        let cert = ObmCertificate::from_obm_bytes(GOLDEN_MODEL, mode).unwrap();
        assert_eq!(cert.blueprint.model_id, 0xffff); // CustomTestGeometry
        assert_eq!(cert.sources.len(), 1);
        assert_eq!(cert.sources[0].source_id, 1);
        assert_eq!(cert.to_obm_bytes().unwrap(), GOLDEN_MODEL);
    }
    let proof = ObpProof::from_obp_bytes(GOLDEN_PROOF, true).unwrap();
    assert!(matches!(proof.statement, ProofStatement::PublicMatrix(_)));
    assert_eq!(
        proof
            .openings
            .segments
            .iter()
            .map(|s| s.source_id)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(proof.to_obp_bytes().unwrap(), GOLDEN_PROOF);
    let stmt = expected_public_matrix();
    assert_eq!(
        encode_public_matrix_statement_json(&stmt)
            .unwrap()
            .as_bytes(),
        GOLDEN_STATEMENT
    );
    let report = verify_public_fixture_obp_bytes(&stmt, GOLDEN_PROOF).unwrap();
    let (timed, phases) =
        oboro_verifier::measure_public_fixture_verification(&stmt, GOLDEN_PROOF).unwrap();
    assert_eq!(timed, report);
    assert!(
        phases.preflight_and_decode
            + phases.transcript_and_sumcheck
            + phases.merkle
            + phases.column_checks
            <= phases.total
    );
    assert_eq!(report.proof_bytes, 220_694);
    assert_eq!(report.verified_queries, 872);
    let strict = verify_obp_bytes(&stmt, GOLDEN_PROOF).unwrap_err();
    assert_eq!(strict, VerifyError::ConfidentialProfileUnavailable);
    assert_eq!(strict.code(), ErrorCode::VRFY_013);
}

#[test]
fn golden_v1_rejects_an_unsupported_version_and_changed_leaf_salt() {
    let stmt = expected_public_matrix();
    let mut model = GOLDEN_MODEL.to_vec();
    let mut proof = GOLDEN_PROOF.to_vec();
    model[4] = 2;
    proof[4] = 2;
    let version = WireError::UnsupportedVersion { version: 2 };
    assert_eq!(version.code(), ErrorCode::WIRE_003);
    assert_eq!(
        oboro_verifier::ObmCertificate::from_obm_bytes(&model).unwrap_err(),
        VerifyError::Wire(version.clone())
    );
    assert_eq!(
        verify_public_fixture_obp_bytes(&stmt, &proof).unwrap_err(),
        VerifyError::Wire(version)
    );

    // A structurally valid substitute model must still match the external anchor.
    let mut replacement = stmt.model.clone();
    replacement.model_root[0] ^= 1;
    let anchor = parse_public_matrix_anchor_json(GOLDEN_STATEMENT).unwrap();
    let mismatch = bind_public_matrix_anchor(anchor, replacement).unwrap_err();
    assert_eq!(mismatch, VerifyError::HeaderMismatchWithStatement);
    assert_eq!(mismatch.code(), ErrorCode::VRFY_008);

    let mut proof = ObpProof::from_obp_bytes(GOLDEN_PROOF, true).unwrap();
    proof.openings.segments[0].leaf_salts[0][0] ^= 1;
    let changed = proof.to_obp_bytes().unwrap();
    let failed = verify_public_fixture_obp_bytes(&stmt, &changed).unwrap_err();
    assert_eq!(failed, VerifyError::Merkle(MerkleError::RootMismatch));
    assert_eq!(failed.code(), ErrorCode::PCS_005);
}

#[test]
fn compact_proof_exercises_all_six_section_decoders() {
    let bytes = corpus!("fuzz_obp_decode/compact-structure");
    let proof = ObpProof::from_obp_bytes(bytes, true).unwrap();
    assert_eq!(proof.to_obp_bytes().unwrap(), bytes);
    assert_eq!(
        oboro_verifier::ObpProof::from_obp_bytes(bytes, true).unwrap_err(),
        VerifyError::MalformedPayload {
            reason: "expected one model and one witness Q44 segment"
        }
    );
}

#[test]
fn bounded_manifest_and_proof_decoders_return_typed_errors() {
    let parse_manifest =
        |bytes: &[u8]| ObmCertificate::from_obm_bytes(bytes, ObmDecodeMode::VerifierOnly);
    assert_eq!(
        parse_manifest(corpus!("fuzz_obm_decode/truncated-header")).unwrap_err(),
        WireError::BufferTooShort { actual: 7 }
    );
    assert_eq!(
        parse_manifest(corpus!("fuzz_obm_decode/source-count-limit")).unwrap_err(),
        WireError::VectorLengthExceeded {
            declared: u32::MAX as usize,
            max_allowed: WireLimits::default().max_sources as usize,
        }
    );
    assert_eq!(
        ObpProof::from_obp_bytes(corpus!("fuzz_obp_decode/truncated-header"), true).unwrap_err(),
        VerifyError::Wire(WireError::BufferTooShort { actual: 4 })
    );
}

#[test]
fn q44_replays_one_rightmost_leaf_against_a_fixed_root() {
    let geometry = Q44SegmentGeometry {
        source_id: 0,
        active_rows: 1,
        tree_depth: 23,
        cap_depth: 11,
    };
    let queries = [(1 << 23) - 1];
    let limits = WireLimits::default();
    let decode = |bytes: &[u8]| -> Result<Q44OpeningBundle, VerifyError> {
        let mut cursor = WireCursor::new(bytes);
        let bundle = Q44OpeningBundle::decode_segment(&mut cursor, geometry, &queries, &limits)?;
        cursor.ensure_empty(Some(5))?;
        Ok(bundle)
    };
    let bytes = corpus!("fuzz_q44_frontier/one-leaf");
    let one_leaf = decode(bytes).unwrap();
    assert_eq!(
        one_leaf
            .encode_segment(geometry, &queries, &limits)
            .unwrap(),
        bytes
    );
    // SHA-512 using the source-0 leaf ([0x44;64] salt, column [1]) and 23 left siblings [0x33;64].
    let root_hex = concat!(
        "5be637830a2d77065e74fd8bbd7dedb3591e7a17d9359c0469f7cf41a4c9177c",
        "24532175c7dab1c601049caf90c74f45727ebf3dab6a9e466a8df37dff2089ec"
    );
    let root =
        std::array::from_fn(|i| u8::from_str_radix(&root_hex[2 * i..2 * i + 2], 16).unwrap());
    one_leaf
        .verify_segment(geometry, &queries, &root, &limits)
        .unwrap();
    assert_eq!(
        decode(corpus!("fuzz_q44_frontier/frontier-mismatch")).unwrap_err(),
        VerifyError::Merkle(MerkleError::Q44FrontierMalformed)
    );
    assert_eq!(
        decode(corpus!("fuzz_q44_frontier/noncanonical-m31")).unwrap_err(),
        VerifyError::Wire(WireError::NonCanonicalM31 { raw: 0x7fff_ffff })
    );
}

#[test]
fn malformed_statements_return_invalid_data() {
    for bytes in [
        corpus!("fuzz_statement_json/truncated.json"),
        corpus!("fuzz_statement_json/duplicate-field.json"),
        corpus!("fuzz_statement_json/epoch-overflow.json"),
    ] {
        assert_eq!(
            parse_public_matrix_anchor_json(bytes).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
    }
}
