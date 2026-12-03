use oboro_core::M31;
use oboro_pcs::{eval_circle_coeff_row, CirclePoint};

#[test]
fn two_coefficient_circle_code_has_distance_two_on_four_points() {
    let domain = CirclePoint::standard_coset_domain(2).unwrap();
    // A nonconstant word a + by has zeros only at y = -a/b. A nonzero
    // constant has weight four. It suffices to check each y in the domain.
    let min_weight = domain
        .iter()
        .map(|root| {
            let coeffs = [-root.y, M31::ONE];
            domain
                .iter()
                .filter(|&&point| eval_circle_coeff_row(&coeffs, 1, point) != M31::ZERO)
                .count()
        })
        .min();
    assert_eq!(min_weight, Some(2));
}

#[test]
fn reshaped_circle_rows_at_index_zero_do_not_determine_the_prior_symbol() {
    let prior_point = CirclePoint::standard_coset_domain(3).unwrap()[0];
    let next_point = CirclePoint::standard_coset_domain(2).unwrap()[0];
    let nonzero = [-next_point.y, M31::ONE, M31::ZERO, M31::ZERO];
    let zero = [M31::ZERO; 4];

    for (a, b) in nonzero.chunks_exact(2).zip(zero.chunks_exact(2)) {
        assert_eq!(
            eval_circle_coeff_row(a, 1, next_point),
            eval_circle_coeff_row(b, 1, next_point)
        );
    }

    let prior_value = eval_circle_coeff_row(&nonzero, 2, prior_point);
    assert_eq!(prior_value, prior_point.y - next_point.y);
    assert_ne!(prior_value, eval_circle_coeff_row(&zero, 2, prior_point));
}
