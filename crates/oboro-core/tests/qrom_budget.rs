use oboro_core::transcript::{QromWorldBBudget, TranscriptError, WORLD_B_C_LIFT};

#[test]
fn rejects_error_hidden_by_round_to_nearest() {
    // At N=0, ignoring the +1 in (2^101 + 1)^2 gives *exactly* 128 bits.
    // The true lifted error is strictly greater than 2^-128.
    let boundary = 2.0_f64.powi(-353);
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
