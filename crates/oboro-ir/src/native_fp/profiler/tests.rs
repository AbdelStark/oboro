use super::*;
use crate::native_fp::{bf16_dot, TieZoneTier};

const ONE: u16 = 0x3f80;
const HALF: u16 = 0x3f00;
const HALF_ULP: u16 = 0x3b80; // 2^-8, half of the spacing just above 1
const TINY: u16 = 0x2b80; // 2^-40, below the cutoff for a dot containing 1
const TIE_ROW: [u16; 4] = [ONE, HALF_ULP, TINY, TINY | 0x8000];

fn check_dot(a: &[u16], b: &[u16], bits: u16, midpoint: bool, fallback: bool) {
    let (observed, hit) = bf16_dot_profiled(a, b).unwrap();
    assert_eq!(observed, bf16_dot(a, b).unwrap());
    assert_eq!(
        (observed.bits, hit, observed.used_fallback),
        (bits, midpoint, fallback)
    );
}

#[test]
fn exact_midpoints_include_asymmetric_binades_and_subnormal_transitions() {
    check_dot(&[0x8000], &[ONE], 0, false, false);
    check_dot(&[1], &[HALF], 0, true, false);
    check_dot(&[0x8001], &[HALF], 0x8000, true, false);
    check_dot(&[0x007f, 1], &[ONE, HALF], 0x0080, true, false);
    // Below 1 the adjacent spacing is 2^-8; above it the spacing is 2^-7.
    check_dot(&[ONE, 0xbb00], &[ONE; 2], ONE, true, false);
    check_dot(&[ONE, HALF_ULP], &[ONE; 2], ONE, true, false);
    check_dot(&[ONE, HALF_ULP, TINY], &[ONE; 3], ONE + 1, false, true);
    check_dot(&TIE_ROW, &[ONE; 4], ONE, true, true);
    check_dot(&[ONE, TINY], &[ONE; 2], ONE, false, false);
}

#[test]
fn agreeing_rounded_endpoints_require_actual_equality_to_a_midpoint_boundary() {
    // At 1 + 1.5 ULP the upper neighbor is even. A positive omitted term
    // displaces the exact sum from that midpoint, but both bounds round up.
    check_dot(&[ONE + 1, HALF_ULP, TINY], &[ONE; 3], ONE + 2, false, false);
    // Here both omitted terms are exact in the head grid. Their sum cancels
    // the retained 2^-32, so the exact result *does* attain the lower bound.
    const NEG_POW_NEG33: u16 = 0xaf00;
    let a = [ONE + 1, HALF_ULP, 0x2f80, NEG_POW_NEG33, NEG_POW_NEG33];
    check_dot(&a, &[ONE; 5], ONE + 2, true, false);
    let negative = a.map(|v| v ^ 0x8000);
    check_dot(&negative, &[ONE; 5], (ONE + 2) | 0x8000, true, false);
}

fn tied_weights(outputs: usize, ties: usize) -> Vec<u16> {
    let mut weights = vec![0; outputs * TIE_ROW.len()];
    for row in weights.chunks_exact_mut(TIE_ROW.len()).take(ties) {
        row.copy_from_slice(&TIE_ROW);
    }
    weights
}

#[test]
fn profiles_observe_zero_point_zero_five_one_ten_and_full_percent_on_actual_rows() {
    use TieZoneTier::{Tier1Compact, Tier2Dense, Tier3Complete};
    for (outputs, ties, basis_points, tier) in [
        (64, 0, 0, Tier1Compact),
        (2000, 1, 5, Tier1Compact),
        (6500, 65, 100, Tier2Dense),
        (1000, 100, 1000, Tier3Complete),
        (65, 65, 10000, Tier3Complete),
    ] {
        let weights = tied_weights(outputs, ties);
        let p = profile_public_bf16_projection(
            &[ONE; 4],
            &weights,
            4,
            Bf16TieZonePolicy::UniformTiered,
        )
        .unwrap();
        assert_eq!(
            (p.input_rows, p.weight_rows, p.reduction_width, p.outputs),
            (1, outputs, 4, outputs)
        );
        assert_eq!((p.exact_midpoints, p.interval_fallbacks), (ties, ties));
        assert_eq!(p.exact_midpoints * 10_000, basis_points * p.outputs);
        assert_eq!(p.plan.tier, tier);
    }
}

#[test]
fn rectangular_source_rows_keep_different_midpoint_and_fallback_events_separate() {
    let a = [ONE, ONE, ONE, ONE, ONE, 0, ONE, ONE];
    let w = [ONE, HALF_ULP, 0, 0, ONE, HALF_ULP, TINY, 0, ONE, 0, 0, 0];
    let p = profile_public_bf16_projection(&a, &w, 4, Bf16TieZonePolicy::FixedComplete).unwrap();
    assert_eq!((p.input_rows, p.weight_rows, p.outputs), (2, 3, 6));
    // The undisturbed first midpoint is fast, and the slightly high second
    // dot falls back without being a midpoint. The other four outputs are clear.
    assert_eq!((p.exact_midpoints, p.interval_fallbacks), (1, 1));
    assert_eq!(
        (p.plan.tier, p.plan.capacity),
        (TieZoneTier::Tier3Complete, 6)
    );
}

#[test]
fn projections_select_tiers_before_combining_any_counts() {
    let policy = Bf16TieZonePolicy::UniformTiered;
    let first =
        profile_public_bf16_projection(&[ONE; 4], &tied_weights(8000, 65), 4, policy).unwrap();
    let second = profile_public_bf16_projection(&[ONE], &[0; 8000], 1, policy).unwrap();
    assert_eq!(first.plan.tier, TieZoneTier::Tier2Dense);
    assert_eq!(second.plan.tier, TieZoneTier::Tier1Compact);
    assert_eq!(
        policy
            .plan(
                first.outputs + second.outputs,
                first.interval_fallbacks + second.interval_fallbacks
            )
            .unwrap()
            .tier,
        TieZoneTier::Tier1Compact
    );
}

#[test]
fn maximum_width_and_late_errors_are_checked() {
    let x = vec![ONE; MAX_NATIVE_DOT_LEN];
    let mut w = vec![0; MAX_NATIVE_DOT_LEN];
    w[..4].copy_from_slice(&TIE_ROW);
    let p = profile_public_bf16_projection(
        &x,
        &w,
        MAX_NATIVE_DOT_LEN,
        Bf16TieZonePolicy::FixedComplete,
    )
    .unwrap();
    assert_eq!(
        (
            p.reduction_width,
            p.outputs,
            p.exact_midpoints,
            p.interval_fallbacks
        ),
        (MAX_NATIVE_DOT_LEN, 1, 1, 1)
    );
    let policy = Bf16TieZonePolicy::UniformTiered;
    for (a, b, k) in [
        (&[][..], &[ONE][..], 1),
        (&[ONE][..], &[][..], 1),
        (&[ONE][..], &[ONE][..], 0),
        (&[ONE; 3][..], &[ONE; 2][..], 2),
        (&[ONE; 2][..], &[ONE; 3][..], 2),
        (&[ONE][..], &[ONE][..], MAX_NATIVE_DOT_LEN + 1),
    ] {
        assert_eq!(
            profile_public_bf16_projection(a, b, k, policy),
            Err(NativeFpError::Shape)
        );
    }
    assert_eq!(
        profile_public_bf16_projection(&[ONE], &[ONE, 0x7f81], 1, policy),
        Err(NativeFpError::NonFinite)
    );
    assert_eq!(
        profile_public_bf16_projection(&[0x7f7f], &[ONE, 0x4000], 1, policy),
        Err(NativeFpError::Overflow)
    );
}

#[cfg(target_pointer_width = "32")]
#[test]
fn output_count_overflow_is_checked_before_scanning() {
    let rows = vec![ONE; 1 << 16];
    assert_eq!(
        profile_public_bf16_projection(&rows, &rows, 1, Bf16TieZonePolicy::UniformTiered),
        Err(NativeFpError::Shape)
    );
}
