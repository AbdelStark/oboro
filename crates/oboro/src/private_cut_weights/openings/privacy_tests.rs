//! Exact field-view coupling for two different signed sources. Hashes, salts,
//! the random oracle and the PRG are outside these field-only experiments.
use super::*;
use crate::core::Ext16M31 as F;

fn eval(row: &[F], q: usize) -> F {
    let generator = CirclePoint::subgroup_generator(7).unwrap();
    eval_circle_coeff_row_ext(row, 4, generator.mul_scalar(2 * q as u64 + 1))
}

fn physical(logical: &[F], seed: i64) -> Vec<F> {
    let mut row = vec![F::ZERO; 16];
    for (i, p) in row[..3].iter_mut().enumerate() {
        *p = F::from_i64(seed + i as i64);
    }
    row[3..3 + logical.len()].copy_from_slice(logical);
    row
}

fn hide_changes_at_original_indices(first: &[F], second: &mut [F], qs: [usize; 2]) {
    // The odd, length-three prefix has rank two on the two prescribed Circle points.
    let [a, b] = qs;
    let da = eval(first, a) - eval(second, a);
    let db = eval(first, b) - eval(second, b);
    let basis: Vec<_> = (0..3)
        .map(|i| {
            let mut unit = [F::ZERO; 16];
            unit[i] = F::ONE;
            [eval(&unit, a), eval(&unit, b)]
        })
        .collect();
    for i in 0..3 {
        for j in i + 1..3 {
            let [x, y] = basis[i];
            let [u, v] = basis[j];
            if let Some(inv) = (x * v - u * y).inv() {
                second[i] += (da * v - u * db) * inv;
                second[j] += (x * db - da * y) * inv;
                return;
            }
        }
    }
    panic!("odd physical mask prefix lost sampled rank");
}

fn mix_rows(a: &[F], b: &[F], g: F) -> Vec<F> {
    a.iter().zip(b).map(|(&x, &y)| x + g * y).collect()
}

fn translate_ood(first: &[F], second: &[F], ood: &[F], g: F) -> Vec<F> {
    let inv = g.inv().unwrap();
    first
        .iter()
        .zip(second)
        .zip(ood)
        .map(|((&x, &y), &o)| o + (x - y) * inv)
        .collect()
}

fn check_signed_sources(adaptive: bool) {
    // One source variable and K(y)=1-y. The first coefficient in each signed
    // pair is the unblinded sum. One nonzero gamma mixes both physical rows.
    let r = F::Z;
    let k = F::ONE - r;
    let w1 = [F::from_i64(5), F::from_i64(-3)];
    let w2 = [F::from_i64(-7), F::from_i64(17)];
    let (a, b) = (w1[0] - w2[0], (w1[1] - w1[0]) - (w2[1] - w2[0]));
    let t1 = F::from_i64(29);
    let p1 = r * r;
    let t2 = t1 + a;
    let p2 = p1 + eval_mle(&w1, &[r]) - eval_mle(&w2, &[r]);
    let u1 = [F::ZERO; 3];
    let u2 = [a, b - a - a, -b];
    let round = |w: [F; 2], u: [F; 3], t: F| {
        let d = w[1] - w[0];
        [w[0] + u[0], d - w[0] + u[1] + t, -d + u[2]]
    };
    assert_eq!(w1[0] + t1, w2[0] + t2);
    assert_eq!(round(w1, u1, t1), round(w2, u2, t2));
    let m1 = physical(&w1, 31);
    let mut m2 = physical(&w2, 37);
    let mut v1 = physical(&[u1[0], u1[1], u1[2], t1, p1], 41);
    let mut v2 = physical(&[u2[0], u2[1], u2[2], t2, p2], 43);
    v1[0] += r;
    let model_ood1 = physical(&[r, F::from_i64(53)], 47);
    let mask_ood1 = physical(&[F::ONE, -F::ONE, -F::ONE, r * r, r + F::ONE], 59);
    let forms = |model: &[F], masks: &[F]| {
        let [u, t, p] = packed_functionals(&masks[3..8], &[r]).unwrap();
        [eval_mle(&model[3..5], &[r]) + p, u + t - k * p]
    };
    let choose_gamma = |model: &[F], masks: &[F]| {
        if adaptive {
            let [a, d] = forms(model, masks);
            F::from_i64(1 + i64::from((a + d).to_m31_limbs()[0].value() % 61))
        } else {
            r + F::from_i64(3)
        }
    };
    let gamma = choose_gamma(&model_ood1, &mask_ood1);
    let query = |model: &[F], masks: &[F], model_ood: &[F], mask_ood: &[F]| {
        if !adaptive {
            return [3, 19];
        }
        // The entire mixed rows are public before q0. Only q0 cells and these
        // earlier messages influence q1. A fixed verifier coin tape is implicit.
        let z = mix_rows(model, model_ood, gamma);
        let zm = mix_rows(masks, mask_ood, gamma);
        let first = ((z[0] + zm[3]).to_m31_limbs()[0].value() % 64) as usize;
        let observed = eval(model, first) + eval(mask_ood, first);
        let step = (observed.to_m31_limbs()[0].value() % 63) as usize + 1;
        [first, (first + step) % 64]
    };
    let points = query(&m1, &v1, &model_ood1, &mask_ood1);
    hide_changes_at_original_indices(&m1, &mut m2, points);
    hide_changes_at_original_indices(&v1, &mut v2, points);
    // Data prefixes and signed messages remain in the base field.
    assert!(m2
        .iter()
        .all(|v| v.to_m31_limbs()[1..].iter().all(|&x| x == M31::ZERO)));

    let model_ood2 = translate_ood(&m1, &m2, &model_ood1, gamma);
    let mask_ood2 = translate_ood(&v1, &v2, &mask_ood1, gamma);
    assert_eq!(choose_gamma(&model_ood2, &mask_ood2), gamma);
    assert_eq!(query(&m2, &v2, &model_ood2, &mask_ood2), points);
    assert_eq!(forms(&m1, &v1), forms(&m2, &v2));
    assert_eq!(
        forms(&model_ood1, &mask_ood1),
        forms(&model_ood2, &mask_ood2)
    );
    assert_eq!(
        mix_rows(&m1, &model_ood1, gamma),
        mix_rows(&m2, &model_ood2, gamma)
    );
    assert_eq!(
        mix_rows(&v1, &mask_ood1, gamma),
        mix_rows(&v2, &mask_ood2, gamma)
    );
    for q in points {
        for (lhs, rhs) in [
            (&m1, &m2),
            (&model_ood1, &model_ood2),
            (&v1, &v2),
            (&mask_ood1, &mask_ood2),
        ] {
            assert_eq!(eval(lhs, q), eval(rhs, q));
        }
    }

    // Reusing the same physical mask for two mixes reveals each original
    // model coefficient, including both signed message words.
    let second_gamma = gamma + F::ONE;
    let z1 = mix_rows(&m1, &model_ood1, gamma);
    let z2 = mix_rows(&m1, &model_ood1, second_gamma);
    for ((&first, &second), &raw) in z1.iter().zip(&z2).zip(&m1) {
        assert_eq!(second_gamma * first - gamma * second, raw);
    }
}

#[test]
fn different_weights_have_the_same_complete_fixed_query_field_view() {
    check_signed_sources(false);
}

#[test]
fn adaptive_slope_and_second_column_preserve_the_same_signed_source_field_view() {
    check_signed_sources(true);
}

#[test]
fn no_two_tree_ext12_prefix_geometry_meets_the_uncertified_schedule() {
    use crate::core::Ext12M31;

    // At least 24 limbs per tree, hence each rounded row count has >= 5 bits.
    // Grant each tree its best possible row count and more queries than the
    // real logical mask tape can pack. Every permitted schedule is weaker.
    let mut best_bits = 0.0_f64;
    let mut best_geometry = (0, 0);
    for column_bits in 7..30 {
        let c = 1 << column_bits;
        let q = (c - 1).min(MAX_OPENINGS);
        for domain_bits in column_bits + 1..=30 {
            let n = 1 << domain_bits;
            let one = compute_policy3_udr_pcs_error_for::<Ext12M31>(c, n, 5, q).unwrap();
            let two = crate::core::transcript::round_error_up(one + one);
            assert!(require_policy3_security(two).is_err());
            if -two.log2() > best_bits {
                best_bits = -two.log2();
                best_geometry = (c, n);
            }
        }
    }
    assert_eq!(best_geometry, (2048, 4096));
    assert!((358.26..358.27).contains(&best_bits));
}

#[cfg(feature = "proving")]
mod joint;
