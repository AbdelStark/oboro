use super::*;

#[test]
fn binade_boundaries_can_admit_two_served_values() {
    // At x=3/512, sigmoid(x)-1/2 is between 3/2054 and 3/2042.
    // Negating x puts sigmoid between the last BF16 below 1/2 and 1/2.
    // Both encodings satisfy half of their own ULP, despite different spacings.
    assert_eq!(
        Bf16Unary::Sigmoid.accepted_magnitudes(0xbbc0).unwrap(),
        Some((0x3eff, 0x3f00))
    );
    for y in [0x3eff, 0x3f00] {
        Bf16Unary::Sigmoid.check(0xbbc0, y).unwrap();
    }
    assert_eq!(
        Bf16Unary::Sigmoid.check(0xbbc0, 0x3efe),
        Err(NativeFpError::EnclosureMismatch)
    );
    assert_eq!(
        Bf16Unary::Sigmoid.check(0xbbc0, 0x3f01),
        Err(NativeFpError::EnclosureMismatch)
    );

    // exp(-3/1024) has the same two-output situation just below 1.
    assert_eq!(
        Bf16Unary::Exp.accepted_magnitudes(0xbb40).unwrap(),
        Some((0x3f7f, 0x3f80))
    );
    assert_eq!(
        Bf16Unary::Sigmoid.accepted_magnitudes(0x3bc0).unwrap(),
        Some((0x3f00, 0x3f00))
    );
    assert_eq!(
        Bf16Unary::Silu.accepted_magnitudes(0x3bc0).unwrap(),
        Some((0x3b41, 0x3b41))
    );
    assert_eq!(
        Bf16Unary::Exp.accepted_magnitudes(0x3b80).unwrap(),
        Some((0x3f81, 0x3f81))
    );
}

#[test]
fn sign_empty_set_and_nonfinite_encodings_are_distinct() {
    for x in [0, 0x8000] {
        Bf16Unary::Exp.check(x, 0x3f80).unwrap();
        Bf16Unary::Sigmoid.check(x, 0x3f00).unwrap();
        for y in [0, 0x8000] {
            Bf16Unary::Silu.check(x, y).unwrap();
        }
    }
    for op in [Bf16Unary::Exp, Bf16Unary::Sigmoid, Bf16Unary::Silu] {
        for y in [0, 0x8000] {
            op.check(0xff7f, y).unwrap();
        }
        for bits in [0x7f80, 0xff80, 0x7f81, 0xffff] {
            assert_eq!(op.accepted_magnitudes(bits), Err(NativeFpError::NonFinite));
            assert_eq!(op.check(bits, 0), Err(NativeFpError::NonFinite));
            assert_eq!(op.check(0x7f7f, bits), Err(NativeFpError::NonFinite));
        }
    }
    assert_eq!(Bf16Unary::Exp.accepted_magnitudes(0x7f7f).unwrap(), None);
    assert_eq!(
        Bf16Unary::Exp.check(0x7f7f, 0x7f7f),
        Err(NativeFpError::EnclosureMismatch)
    );
    assert_eq!(
        Bf16Unary::Sigmoid.check(0xbbc0, 0xbeff),
        Err(NativeFpError::EnclosureMismatch)
    );
    let (low, _) = Bf16Unary::Silu
        .accepted_magnitudes(0xbbc0)
        .unwrap()
        .unwrap();
    Bf16Unary::Silu.check(0xbbc0, low | 0x8000).unwrap();
    assert_eq!(
        Bf16Unary::Silu.check(0xbbc0, low),
        Err(NativeFpError::EnclosureMismatch)
    );
}

#[test]
fn all_supplied_positions_are_checked() {
    let inputs = [0xbbc0, 0, 0x3bc0, 0x8000, 0xbbc0];
    let served = [0x3eff, 0x3f00, 0x3f00, 0x3f00, 0x3f00];
    Bf16Unary::Sigmoid.check_rows(&inputs, &served).unwrap();
    for at in 0..inputs.len() {
        let mut wrong = served;
        wrong[at] = 0x3f03;
        assert_eq!(
            Bf16Unary::Sigmoid.check_rows(&inputs, &wrong),
            Err(NativeFpError::EnclosureMismatch)
        );
    }
    assert_eq!(
        Bf16Unary::Exp.check_rows(&[], &[]),
        Err(NativeFpError::Shape)
    );
    assert_eq!(
        Bf16Unary::Exp.check_rows(&inputs, &served[1..]),
        Err(NativeFpError::Shape)
    );
}

#[test]
fn embedded_runs_cover_the_finite_domain_and_digest_matches_the_registered_image() {
    let table = Table::parse(BYTES).unwrap();
    let hex = concat!(
        "9697b8221600890e5575575d2c832685",
        "c21368da6d53465edeb6255d1dd035ea",
        "54cd40bcd3bd3c402dd06e5755d4348c",
        "2e7c85ffe9834a6fada59437a5a0e57c",
    );
    let expected =
        core::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
    assert_eq!(bf16_unary_table_digest(), expected);

    // Independent expansion of each registered progression, in group/magnitude
    // order, as two little-endian u16 bounds (ffff,ffff for an empty set).
    let mut expanded = oboro_core::Sha512::new();
    for group in 0..GROUPS {
        for x in 0..FINITE_END {
            let (low, high) = table.lookup(group, x).unwrap_or((EMPTY, EMPTY));
            expanded.update(&low.to_le_bytes());
            expanded.update(&high.to_le_bytes());
        }
    }
    let hex = concat!(
        "3fa1ac4926ab65b3e7a500b57b37a67d",
        "c9077ec89b01a43100ed44422d151161",
        "4ffddc668cca744cd49c57e1c8b647a0",
        "426486b01480bd3ac57083c02ea976ab",
    );
    let expected =
        core::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
    assert_eq!(expanded.finalize(), expected);
}

#[test]
fn malformed_directory_progressions_and_sentinels_are_rejected() {
    // One run per sign/function. Only the test can pass external bytes to the parser.
    let mut image = DOMAIN.to_vec();
    for i in 0..=GROUPS as u32 {
        image.extend_from_slice(&i.to_le_bytes());
    }
    let records = image.len();
    for _ in 0..GROUPS {
        for word in [FINITE_END, 0, 0] {
            image.extend_from_slice(&word.to_le_bytes());
        }
        image.push(0);
    }
    Table::parse(&image).unwrap();
    let invalid = |raw: &[u8]| {
        assert!(matches!(
            Table::parse(raw),
            Err(NativeFpError::InvalidEncoding)
        ))
    };
    for n in [0, DOMAIN.len() - 1, records - 1, image.len() - 1] {
        invalid(&image[..n]);
    }
    for (offset, change) in [
        (0, b'x'),
        (DOMAIN.len(), 1),              // first index must be zero
        (DOMAIN.len() + 4, 0),          // duplicate directory index
        (DOMAIN.len() + GROUPS * 4, 7), // past end of record area
        (records, 0x7f),                // last input omitted
        (records + 2, 1),               // reversed output interval
        (records + 4, 2),               // more than two adjacent magnitudes
        (records + 6, 2),               // unknown stride
        (records + 6, 0xff),            // decreasing run goes below zero
    ] {
        let mut broken = image.clone();
        broken[offset] = change;
        invalid(&broken);
    }
    let mut broken = image.clone();
    broken[records + 2..records + 4].copy_from_slice(&EMPTY.to_le_bytes());
    invalid(&broken);
    broken[records + 4..records + 6].copy_from_slice(&EMPTY.to_le_bytes());
    broken[records + 6] = 1;
    invalid(&broken);
    let mut broken = image;
    broken[records + 2..records + 4].copy_from_slice(&1u16.to_le_bytes());
    broken[records + 4..records + 6].copy_from_slice(&1u16.to_le_bytes());
    broken[records + 6] = 1; // final magnitude would encode infinity
    invalid(&broken);
}
