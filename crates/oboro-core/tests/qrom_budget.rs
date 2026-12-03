use oboro_core::transcript::{
    binary64_power_of_two, QromWorldBBudget, TranscriptError, WORLD_B_C_LIFT,
};

#[test]
fn powers_of_two_match_binary64_encodings() {
    for (exponent, bits) in [
        (i32::MIN, 0),
        (-1075, 0),
        (-1074, 1),
        (-1073, 2),
        (-1023, 0x0008_0000_0000_0000),
        (-1022, 0x0010_0000_0000_0000),
        (-360, 0x2970_0000_0000_0000),
        (-128, 0x37f0_0000_0000_0000),
        (-31, 0x3e00_0000_0000_0000),
        (0, 0x3ff0_0000_0000_0000),
        (222, 0x4dd0_0000_0000_0000),
        (372, 0x5730_0000_0000_0000),
        (1023, 0x7fe0_0000_0000_0000),
        (1024, 0x7ff0_0000_0000_0000),
        (i32::MAX, 0x7ff0_0000_0000_0000),
    ] {
        assert_eq!(
            binary64_power_of_two(exponent).to_bits(),
            bits,
            "{exponent}"
        );
    }
}

#[test]
fn world_b_accepts_exactly_through_the_128_bit_cutoff() {
    // With no algebraic error and lift 8, these successive PCS errors produce
    // the predecessor of 2^-128, the cutoff itself, and its successor after
    // all conservative rounding steps in the public budget calculation.
    for (pcs_bits, bound_bits, accepted) in [
        (0x29df_ffff_ffff_fff7, 0x37ef_ffff_ffff_ffff, true),
        (0x29df_ffff_ffff_fff8, 0x37f0_0000_0000_0000, true),
        (0x29df_ffff_ffff_fff9, 0x37f0_0000_0000_0001, false),
    ] {
        let pcs = f64::from_bits(pcs_bits);
        let bound = QromWorldBBudget::zero_pow_error_bound(0, pcs, WORLD_B_C_LIFT).unwrap();
        assert_eq!(bound.to_bits(), bound_bits);
        let result = QromWorldBBudget::evaluate_zero_pow_with_pcs(0, pcs, WORLD_B_C_LIFT);
        if accepted {
            assert!(result.is_ok());
        } else {
            assert!(matches!(
                result,
                Err(TranscriptError::InsufficientPqQromSecurity { .. })
            ));
        }
    }
}

#[test]
fn rejects_error_hidden_by_round_to_nearest() {
    // At N=0, ignoring the +1 in (2^101 + 1)^2 gives *exactly* 128 bits.
    // The true lifted error is strictly greater than 2^-128.
    let boundary = f64::from_bits(0x29e0_0000_0000_0000); // 2^-353
    assert!(matches!(
        QromWorldBBudget::evaluate_zero_pow_with_pcs(0, boundary, WORLD_B_C_LIFT),
        Err(TranscriptError::InsufficientPqQromSecurity { .. })
    ));
    assert!(
        QromWorldBBudget::evaluate_zero_pow_with_pcs(0, boundary / 2.0, WORLD_B_C_LIFT).is_ok()
    );
}

#[test]
fn malformed_or_weaker_lifts_fail_closed() {
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
        assert!(matches!(
            QromWorldBBudget::evaluate_zero_pow_with_pcs(1, invalid, WORLD_B_C_LIFT),
            Err(TranscriptError::InvalidPcsError { .. })
        ));
    }
    for lift in [0, WORLD_B_C_LIFT - 1] {
        assert!(matches!(
            QromWorldBBudget::evaluate_zero_pow_with_pcs(1, 0.0, lift),
            Err(TranscriptError::InvalidLiftFactor { .. })
        ));
    }
    assert!(QromWorldBBudget::evaluate_zero_pow_with_pcs(0, 0.0, WORLD_B_C_LIFT).is_err());
    assert!(QromWorldBBudget::evaluate_zero_pow_with_pcs(1, f64::MAX, u64::MAX).is_err());
}
