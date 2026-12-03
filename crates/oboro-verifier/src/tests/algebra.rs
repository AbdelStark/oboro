use crate::{
    build_eq_table, eval_boolean_mle_ext12, eval_deg2_from_012, eval_ext12_circle_coeff_row,
    eval_packed_stele_u_psc, halve_ext12, hash_u1_rows, verify_stele_u_homogeneous_subspace,
    VerifyError,
};
use oboro_core::{Ext12M31, M31, M31_PRIME};
use oboro_pcs::CirclePoint;

fn scalar(n: i64) -> Ext12M31 {
    Ext12M31::from_i64(n)
}

fn full_width(seed: u32) -> Ext12M31 {
    Ext12M31::from_m31_limbs(core::array::from_fn(|i| M31::new(seed + 37 * i as u32)))
}

#[test]
fn halving_matches_modular_integer_division_in_every_limb() {
    let limbs = [
        0,
        1,
        2,
        3,
        5,
        6,
        42,
        43,
        12344,
        12345,
        M31_PRIME - 2,
        M31_PRIME - 1,
    ];
    let input = Ext12M31::from_m31_limbs(limbs.map(M31::new));
    // 2^30 is the inverse of 2 modulo 2^31 - 1. This product fits in u64.
    let expected = limbs.map(|n| ((u64::from(n) << 30) % u64::from(M31_PRIME)) as u32);
    assert_eq!(halve_ext12(input).to_m31_limbs().map(M31::value), expected);
}

#[test]
fn interpolation_recovers_constant_linear_and_quadratic_polynomials() {
    let a = full_width(13);
    for (b, c) in [
        (scalar(0), scalar(0)),
        (full_width(71), scalar(0)),
        (full_width(71), full_width(23)),
    ] {
        let polynomial = |x: Ext12M31| a + b * x + c * (x * x);
        let samples = [0, 1, 2].map(|i| polynomial(scalar(i)));
        for point in [scalar(0), scalar(1), scalar(2), scalar(-1), full_width(5)] {
            assert_eq!(eval_deg2_from_012(&samples, point), polynomial(point));
        }
    }
}

#[test]
fn equality_table_uses_the_first_coordinate_as_the_low_bit() {
    assert_eq!(build_eq_table(&[]), [Ext12M31::ONE]);
    // The Boolean tensor product of (-1,2), (-2,3) and (-4,5).
    assert_eq!(
        build_eq_table(&[2, 3, 5].map(scalar)),
        [-8, 16, 12, -24, 10, -20, -15, 30].map(scalar)
    );
    assert_eq!(
        build_eq_table(&[1, 0, 1].map(scalar)),
        [0, 0, 0, 0, 0, 1, 0, 0].map(scalar)
    );
}

#[test]
fn multilinear_extension_matches_a_polynomial_from_its_boolean_values() {
    let polynomial =
        |x, y, z| full_width(7) + scalar(3) * x + full_width(19) * y * z + scalar(-11) * x * y * z;
    let values: [_; 8] = core::array::from_fn(|i| {
        polynomial(
            scalar((i & 1) as i64),
            scalar(((i >> 1) & 1) as i64),
            scalar((i >> 2) as i64),
        )
    });
    for [x, y, z] in [
        [scalar(1), scalar(1), scalar(0)],
        [full_width(2), scalar(-3), Ext12M31::W],
    ] {
        assert_eq!(
            eval_boolean_mle_ext12(&values, &[x, y, z]),
            polynomial(x, y, z)
        );
    }
    assert_eq!(eval_boolean_mle_ext12(&[full_width(9)], &[]), full_width(9));
}

#[test]
fn homogeneous_stele_mask_matches_the_sum_over_the_four_boolean_vertices() {
    // U(x,y) = (2x - 4x²)y - 3 + 4y + 3y² has vertex values -3, -3, 4, 2.
    for offset in [-1, 0, 1] {
        let packed = [0, 2, -4, -3 + offset, 4, 3].map(scalar);
        let vertex_sum: i64 = [-3, -3, 4, 2].into_iter().map(|u| u + offset).sum();
        let expected = if vertex_sum == 0 {
            Ok(())
        } else {
            Err(VerifyError::SteleUZeroSumViolated)
        };
        assert_eq!(verify_stele_u_homogeneous_subspace(&packed, 2), expected);
    }
    // The polynomial y - y vanishes, but its first univariate has a nonzero constant.
    assert_eq!(
        verify_stele_u_homogeneous_subspace(&[1, 0, 0, 0, -1, 0].map(scalar), 2),
        Err(VerifyError::SteleUZeroSumViolated)
    );
    assert_eq!(verify_stele_u_homogeneous_subspace(&[], 0), Ok(()));
    for rounds in [2, usize::MAX] {
        assert!(matches!(
            verify_stele_u_homogeneous_subspace(&[scalar(0); 5], rounds),
            Err(VerifyError::MalformedPayload { .. })
        ));
    }
}

#[test]
fn packed_stele_and_psc_evaluate_the_suffix_terms_and_digit_blinds() {
    let packed = [0, 2, -4, -3, 4, 3, 13, 17, 19, 23].map(scalar);
    for (x, y, z, beta) in [
        (scalar(0), scalar(1), scalar(0), scalar(0)),
        (full_width(3), scalar(-2), full_width(7), Ext12M31::W),
    ] {
        let stele =
            (scalar(2) * x - scalar(4) * x * x) * y - scalar(3) + scalar(4) * y + scalar(3) * y * y;
        let digit_blinds = scalar(19) * x * y + scalar(23) * x * y * beta;
        let psc = scalar(13) * z + scalar(17) * z * z;
        assert_eq!(
            eval_packed_stele_u_psc(&packed, &[x, y], z, beta),
            stele + digit_blinds + psc
        );
        assert_eq!(
            eval_packed_stele_u_psc(&packed[6..], &[], z, beta),
            scalar(19) + scalar(23) * beta + psc
        );
    }
}

#[test]
fn circle_coefficients_match_the_expanded_three_bit_basis() {
    let row: [_; 8] = core::array::from_fn(|i| full_width(13 + i as u32 * 23));
    for point in [
        CirclePoint::IDENTITY,
        CirclePoint::ANTIPODE,
        CirclePoint::from_stereographic(M31::TWO),
    ] {
        let (x, y) = (point.x, point.y);
        // The real part after doubling is x² - y².
        let x2 = x * x - y * y;
        let basis = [M31::ONE, y, x, x * y, x2, y * x2, x * x2, x * y * x2];
        for width in [0, 1, 7, 8] {
            let expected = (0..width).fold(Ext12M31::ZERO, |sum, i| {
                sum + row[i] * Ext12M31::from_m31(basis[i])
            });
            assert_eq!(
                eval_ext12_circle_coeff_row(&row[..width], 3, point),
                expected
            );
        }
        assert_eq!(eval_ext12_circle_coeff_row(&row[..1], 0, point), row[0]);
    }
}

#[test]
fn u1_barrier_matches_the_independent_sha512_wire_vector() {
    // hashlib.sha512 over the ASCII tag, then each LE u64 row length and
    // twelve LE u32 limbs (seed + 37*i) per scalar. The second row is empty.
    let a = [full_width(11)];
    let b = [full_width(700), full_width(1030)];
    let c = [full_width(4097)];
    let digest = hash_u1_rows(&a, &[], &b, &c);
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(
        hex,
        concat!(
            "d2d5c3ec6ef3bf13b63eab2ce75f2adb1b8774bea5da1142acf0decc74e2c94f",
            "73c604b315e20644daebba2153a13c92d1b0a6dde53d15337d71ff9a0f57a32d"
        )
    );
    // Flattened scalar order is identical when the empty row moves.
    assert_ne!(hash_u1_rows(&[], &a, &b, &c), digest);
}
