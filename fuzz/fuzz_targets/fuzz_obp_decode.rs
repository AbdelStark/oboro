#![no_main]

use libfuzzer_sys::fuzz_target;
use oboro_core::sha512;
use oboro_pcs::wire::ObpProof;
use oboro_verifier::{
    parse_public_matrix_anchor_json, verify_public_fixture_obp_bytes, ObmCertificate,
    PublicStatement,
};
use std::sync::LazyLock;

// The verifier receives a fixed statement independently of the input proof.
static DEMO: LazyLock<PublicStatement> = LazyLock::new(|| {
    let manifest = include_bytes!("../corpus/fuzz_obm_decode/demo-manifest");
    let anchor = parse_public_matrix_anchor_json(include_bytes!(
        "../corpus/fuzz_statement_json/demo-statement.json"
    ))
    .expect("valid frozen demo statement");
    assert_eq!(sha512(manifest), anchor.model_manifest_digest);
    PublicStatement {
        model: ObmCertificate::from_obm_bytes(manifest).expect("valid frozen demo manifest"),
        epoch_index: u32::try_from(anchor.epoch).expect("valid demo epoch"),
        world_b_numerator: anchor.world_b_numerator,
        public_io_digest: anchor.public_io_digest,
    }
});

fuzz_target!(|bytes: &[u8]| {
    // Drop the decoded proof before the verifier allocates its own proof state.
    let structurally_valid = ObpProof::from_obp_bytes(bytes, true).is_ok();
    let actual = verify_public_fixture_obp_bytes(&DEMO, bytes);
    #[cfg(feature = "differential-q44")]
    assert_eq!(
        actual,
        oboro_verifier::verify_obp_bytes_with_policy_sequential(
            &DEMO,
            bytes,
            &oboro_verifier::VerifyPolicy::public_fixture_v1(),
        )
    );
    if actual.is_ok() {
        assert!(structurally_valid);
    }
});
