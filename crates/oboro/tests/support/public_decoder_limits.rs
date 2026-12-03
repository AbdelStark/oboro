use oboro::core::{WireCursor, WireError, WireLimits};
use oboro::pcs::wire::{ObmCertificate, ObmDecodeMode, ObpProof};
use oboro::{ErrorCode, OboroErrorCode};

const MANIFEST: &[u8] = include_bytes!("../../../../fuzz/corpus/fuzz_obm_decode/demo-manifest");
const PROOF: &[u8] = include_bytes!("../../../../fuzz/corpus/fuzz_obp_decode/demo-proof");
const SOURCE_COUNT_LIMIT: &[u8] =
    include_bytes!("../../../../fuzz/corpus/fuzz_obm_decode/source-count-limit");

#[test]
fn nc16_maximum_count_rejects_before_element_decode() {
    let limits = WireLimits::default();
    let expected = WireError::VectorLengthExceeded {
        declared: u32::MAX as usize,
        max_allowed: limits.max_sources as usize,
    };
    let bytes = u32::MAX.to_le_bytes();
    let mut cursor = WireCursor::new(&bytes);
    let error = cursor
        .read_vec_bounded::<u8>(limits.max_sources as usize, 1, |_| {
            panic!("source-count preflight must precede any element decode")
        })
        .unwrap_err();
    assert_eq!(error, expected);
    assert_eq!(cursor.remaining(), 0);
    for mode in [ObmDecodeMode::VerifierOnly, ObmDecodeMode::ProverFull] {
        let error = ObmCertificate::from_obm_bytes(SOURCE_COUNT_LIMIT, mode).unwrap_err();
        assert_eq!(error, expected);
        assert_eq!(error.code(), ErrorCode::WIRE_011);
    }
}

#[test]
fn nc16_public_artifacts_accept_the_exact_byte_budget() {
    let exact = WireLimits {
        max_obp_bytes: PROOF.len(),
        max_obm_bytes: MANIFEST.len(),
        ..WireLimits::default()
    };
    assert!(ObmCertificate::from_obm_bytes_with_limits(
        MANIFEST,
        ObmDecodeMode::VerifierOnly,
        &exact
    )
    .is_ok());
    assert!(ObpProof::from_obp_bytes_with_limits(PROOF, true, &exact).is_ok());
    let short = WireLimits {
        max_obp_bytes: PROOF.len() - 1,
        max_obm_bytes: MANIFEST.len() - 1,
        ..exact
    };
    assert_eq!(
        ObmCertificate::from_obm_bytes_with_limits(MANIFEST, ObmDecodeMode::VerifierOnly, &short)
            .unwrap_err()
            .code(),
        ErrorCode::WIRE_011
    );
    assert_eq!(
        ObpProof::from_obp_bytes_with_limits(PROOF, true, &short)
            .unwrap_err()
            .code(),
        ErrorCode::WIRE_011
    );
}
