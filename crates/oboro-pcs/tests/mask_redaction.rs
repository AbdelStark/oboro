use oboro_core::{Ext12M31, M31};
use oboro_pcs::{MaskLedger, MaskPayload, SaltedMerkleTree512, SteleUMask};
use std::fmt::Debug;

#[test]
fn debug_redacts_mask_coefficients_and_merkle_salts() {
    const CANARY: u32 = 0x1337_BEEF;
    const SALT: [u8; 64] = [0xA5; 64];
    let coefficient = M31::new(CANARY);
    let scalar = Ext12M31::from_m31(coefficient);
    let mut ledger = MaskLedger::new(0);
    ledger.register(
        0,
        MaskPayload::PscRow {
            row: vec![scalar; 2],
            claim_blind: scalar,
        },
    );
    let stele = SteleUMask::new_checked(vec![vec![scalar; 3]]).unwrap();
    let tree = SaltedMerkleTree512::build(7, &[vec![coefficient]], vec![SALT]).unwrap();

    let owners: [&dyn Debug; 3] = [&ledger, &stele, &tree];
    let decimal = CANARY.to_string();
    let hex = format!("{CANARY:x}");
    for owner in owners {
        for output in [
            format!("{owner:?}"),
            format!("{owner:#?}"),
            format!("{owner:x?}"),
            format!("{owner:#X?}"),
        ] {
            let lowercase = output.to_ascii_lowercase();
            assert!(output.contains("<REDACTED>"));
            assert!(!lowercase.contains(&decimal));
            assert!(!lowercase.contains(&hex));
            assert!(!lowercase.contains(&"a5".repeat(64)));
            // A root prefix can contain these digits. An individual byte in a
            // Debug-formatted salt array would appear as a complete number.
            for word in lowercase.split(|c: char| !c.is_ascii_alphanumeric()) {
                let digits = word.strip_prefix("0x").unwrap_or(word);
                assert!(digits != "165" && digits != "a5");
            }
        }
    }
}
