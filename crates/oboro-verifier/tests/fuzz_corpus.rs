//! Offline replay of the committed decoder corpus, including the public fixture's full verifier.
use oboro_core::{sha512, WireCursor, WireError, WireLimits};
use oboro_pcs::{
    wire::{ObmCertificate, ObmDecodeMode, ObpProof},
    MerkleError, Q44OpeningBundle, Q44SegmentGeometry,
};
use oboro_verifier::{
    parse_public_matrix_anchor_json, verify_public_fixture_obp_bytes, PublicStatement, VerifyError,
};

macro_rules! corpus {
    ($path:literal) => {
        include_bytes!(concat!("../../../fuzz/corpus/", $path)).as_slice()
    };
}

#[test]
fn public_demo_artifacts_reencode_and_verify_together() {
    // All three public artifacts came from a single CLI demo run.
    let model_bytes = corpus!("fuzz_obm_decode/demo-manifest");
    let proof_bytes = corpus!("fuzz_obp_decode/demo-proof");
    let anchor =
        parse_public_matrix_anchor_json(corpus!("fuzz_statement_json/demo-statement.json"))
            .unwrap();
    assert_eq!(sha512(model_bytes), anchor.model_manifest_digest);
    for mode in [ObmDecodeMode::VerifierOnly, ObmDecodeMode::ProverFull] {
        let cert = ObmCertificate::from_obm_bytes(model_bytes, mode).unwrap();
        assert_eq!(cert.to_obm_bytes().unwrap(), model_bytes);
    }
    let proof = ObpProof::from_obp_bytes(proof_bytes, true).unwrap();
    assert_eq!(proof.to_obp_bytes().unwrap(), proof_bytes);
    let stmt = PublicStatement {
        model: oboro_verifier::ObmCertificate::from_obm_bytes(model_bytes).unwrap(),
        epoch_index: u32::try_from(anchor.epoch).unwrap(),
        public_io_digest: anchor.public_io_digest,
        world_b_numerator: anchor.world_b_numerator,
    };
    let report = verify_public_fixture_obp_bytes(&stmt, proof_bytes).unwrap();
    let (timed, phases) =
        oboro_verifier::measure_public_fixture_verification(&stmt, proof_bytes).unwrap();
    assert_eq!(timed, report);
    assert!(
        phases.preflight_and_decode
            + phases.transcript_and_sumcheck
            + phases.merkle
            + phases.column_checks
            <= phases.total
    );
    assert_eq!(report.proof_bytes, proof_bytes.len());
    assert_eq!(report.verified_queries, 872);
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
