use oboro_core::M31;
use oboro_pcs::{eval_circle_coeff_row, CircleFftPlan, CirclePoint};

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

// Check the domain assumptions in formal/CircleDistance.lean and a word
// attaining N-C at each public Llama 3.1 session level.
#[test]
#[cfg_attr(miri, ignore)]
fn public_circle_levels_have_paired_twiddles_and_attain_the_distance_bound() {
    for (log_n, log_c) in [(19, 18), (16, 14), (12, 10), (8, 6)] {
        let domain = CirclePoint::standard_coset_domain(log_n).unwrap();
        let (n, c) = (1 << log_n, 1 << log_c);
        assert_eq!(domain.len(), n);
        let mut params: Vec<_> = domain
            .iter()
            .map(|&p| {
                let t = p.to_stereographic().unwrap();
                assert_ne!(M31::ONE + t * t, M31::ZERO);
                assert_eq!(CirclePoint::from_stereographic(t), p);
                t.value()
            })
            .collect();
        params.sort_unstable();
        params.dedup();
        assert_eq!(params.len(), n);

        let mut xs = Vec::with_capacity(n / 2);
        for (&p, &q) in domain[..n / 2].iter().zip(domain.iter().rev()) {
            assert_eq!(p.x, q.x);
            assert_ne!(p.y, q.y);
            xs.push(p.x);
        }
        for _ in 1..log_c {
            let half = xs.len() / 2;
            for i in 0..half {
                let x = xs[i];
                assert_eq!(xs[xs.len() - 1 - i], -x);
                assert_ne!(x, -x);
                xs[i] = (x * x).double() - M31::ONE;
            }
            xs.truncate(half);
        }
        assert_eq!(xs.len(), n / c);

        // Subtract the value of the last basis product at the first point.
        let mut coeffs = vec![M31::ZERO; c];
        coeffs[c - 1] = M31::ONE;
        coeffs[0] = -eval_circle_coeff_row(&coeffs, log_c, domain[0]);
        let mut word = vec![M31::ZERO; n];
        CircleFftPlan::new(log_n)
            .unwrap()
            .forward_eval_m31(&coeffs, &mut word)
            .unwrap();
        assert_eq!(word.iter().filter(|&&v| v != M31::ZERO).count(), n - c);
    }
}
