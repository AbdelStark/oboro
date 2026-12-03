#![no_main]

use libfuzzer_sys::fuzz_target;
use oboro_pcs::wire::{ObmCertificate, ObmDecodeMode};

fuzz_target!(|bytes: &[u8]| {
    let verifier_accepts =
        ObmCertificate::from_obm_bytes(bytes, ObmDecodeMode::VerifierOnly).is_ok();
    match ObmCertificate::from_obm_bytes(bytes, ObmDecodeMode::ProverFull) {
        Ok(model) => {
            assert_eq!(verifier_accepts, model.shard_map.is_none());
            assert!(model.to_obm_bytes().expect("decoded canonical manifest") == bytes);
        }
        Err(_) => assert!(!verifier_accepts),
    }
});
