#![no_main]

use libfuzzer_sys::fuzz_target;
use oboro_verifier::parse_public_matrix_anchor_json;

fuzz_target!(|bytes: &[u8]| {
    if let Ok(anchor) = parse_public_matrix_anchor_json(bytes) {
        let text = std::str::from_utf8(bytes).expect("accepted statement is valid UTF-8");
        assert_eq!(
            parse_public_matrix_anchor_json(text.trim().as_bytes()).unwrap(),
            anchor
        );
    }
});
