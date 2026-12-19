//! One fresh field-only run, including the adaptive arithmetic rounds and all
//! raw active row words at two prescribed Circle columns. Roots are excluded.
use super::*;
use crate::ir::bdt_gkr::{CheckInstanceId, CutPartition, CutWeightMember, PublicSelectorMember};
use crate::pcs::{RoundFunctional, SteleUMask};
use crate::private_cut_weights::prover::{tests::masks_for_view, PrivateFold};
use crate::private_cut_weights::MaskedCutMessages;

fn stele_and_blinds(free: &[F]) -> (SteleUMask<F>, [F; 2]) {
    assert_eq!(free.len(), 6);
    let stele =
        SteleUMask::homogeneous(vec![RoundFunctional::Plain { degree: 2 }; 2], &free[..4]).unwrap();
    (stele, [free[4], free[5]])
}

fn packed(free: &[F]) -> Vec<F> {
    let (u, blinds) = stele_and_blinds(free);
    u.round_polys()
        .iter()
        .flatten()
        .copied()
        .chain(blinds)
        .collect()
}

fn run_arithmetic(weights: &[i8; 4], kernel: &[F], free: &[F]) -> (MaskedCutMessages<F>, Vec<F>) {
    let (u, blinds) = stele_and_blinds(free);
    let owner = PrivateFold::new(kernel.to_vec(), weights, &u, &blinds);
    let claim = owner.masked_aggregate();
    let mut draws = Vec::new();
    let messages = owner
        .messages(claim, |claim, [a, b, c]| {
            assert_eq!(*claim, a + a + b + c);
            let r = F::Z * (*claim + a) + F::Z * F::Z * (b + c) + F::from_i64(11);
            *claim = a + r * (b + r * c);
            draws.push(r);
            Ok(r)
        })
        .unwrap();
    (messages, draws)
}

fn folded(rows: &[Vec<F>; 2], r: F) -> Vec<F> {
    rows[0]
        .iter()
        .zip(&rows[1])
        .map(|(&left, &right)| left + r * (right - left))
        .collect()
}

fn physical_weights(w: [i8; 4]) -> [Vec<F>; 2] {
    let w = w.map(|x| F::from_i64(x.into()));
    [physical(&w[..2], 17), physical(&w[2..], 31)]
}

fn scalar_index(v: F, m: u32) -> usize {
    (v.to_m31_limbs()[0].value() % m) as usize
}

#[test]
fn two_adaptive_rounds_and_each_raw_model_row_match_in_one_fresh_cut() {
    let layout = PublicCutWeightPlan::new(
        CutPartition {
            instance_id: CheckInstanceId(41),
            start: 0,
            end: 4,
            weight_elements_read: 4,
        },
        &[CutWeightMember {
            source_id: 1,
            geometry: PublicSelectorMember {
                offset: 0,
                local_bits: 2,
                source_bits: 2,
                source_block: 0,
                selector: None,
            },
        }],
    )
    .unwrap();
    let public_cut = [F::Z + F::from_i64(3), F::Z * F::Z - F::from_i64(5)];
    let mut kernel = [F::ZERO; 4];
    layout
        .fill_boolean_kernel(1, &public_cut, &mut kernel)
        .unwrap();
    let left = [5, -3, -9, 4];
    let right = [-7, 17, 1, 6];
    let free: Vec<_> = (0..6).map(|i| F::Z + F::from_i64(3 * i + 1)).collect();
    let (messages, r) = run_arithmetic(&left, &kernel, &free);
    let other = masks_for_view(&right, &kernel, &r, &messages);
    assert_eq!(
        run_arithmetic(&right, &kernel, &other),
        (messages.clone(), r.clone())
    );
    assert_eq!(masks_for_view(&left, &kernel, &r, &messages), free);
    assert_ne!(free[4], other[4]); // distinct true sums need different aggregate blinds
    let at = layout.source_kernel(1, &public_cut, &r).unwrap();
    let rows = physical_weights(left);
    let mut translated = physical_weights(right);
    let tape = physical(&packed(&free), 41);
    let mut other_tape = physical(&packed(&other), 41);
    let model_ood = physical(&[F::Z, F::from_i64(53)], 47);
    let tape_ood = physical(&packed(&[F::Z * F::Z; 6]), 59);
    let forms = |model: &[F], mask: &[F]| {
        let [u, blind, pad] = packed_functionals(&mask[3..11], &r).unwrap();
        [eval_mle(&model[3..5], &r[1..]) + pad, u + blind - at * pad]
    };
    let choose_gamma = |delta: [F; 2]| {
        F::Z + F::from_i64(scalar_index(delta[0] + delta[1] + messages.mask_correction, 61) as i64)
    };
    let folded_left = folded(&rows, r[0]);
    assert_eq!(
        forms(&folded_left, &tape),
        [messages.masked_weight, messages.mask_correction]
    );
    let delta = forms(&model_ood, &tape_ood);
    let gamma = choose_gamma(delta);
    let mixed_w = mix_rows(&folded_left, &model_ood, gamma);
    let mixed_t = mix_rows(&tape, &tape_ood, gamma);
    let first = scalar_index(mixed_w[0] + mixed_t[3] + messages.masked_aggregate, 64);
    let path = |rows: &[Vec<F>; 2], mask: &[F], wo: &[F], to: &[F]| {
        let first_leaf = eval(&rows[0], first)
            + eval(&rows[1], first)
            + eval(mask, first)
            + eval(wo, first)
            + eval(to, first);
        [first, (first + 1 + scalar_index(first_leaf, 63)) % 64]
    };
    let qs = path(&rows, &tape, &model_ood, &tape_ood);
    for (row, shifted) in rows.iter().zip(&mut translated) {
        hide_changes_at_original_indices(row, shifted, qs);
        assert!(shifted
            .iter()
            .all(|v| v.to_m31_limbs()[1..].iter().all(|&x| x == M31::ZERO)));
    }
    hide_changes_at_original_indices(&tape, &mut other_tape, qs);
    let folded_right = folded(&translated, r[0]);
    let other_model_ood = translate_ood(&folded_left, &folded_right, &model_ood, gamma);
    let other_tape_ood = translate_ood(&tape, &other_tape, &tape_ood, gamma);
    assert_eq!(
        forms(&folded_right, &other_tape),
        forms(&folded_left, &tape)
    );
    assert_eq!(forms(&other_model_ood, &other_tape_ood), delta);
    assert_eq!(
        choose_gamma(forms(&other_model_ood, &other_tape_ood)),
        gamma
    );
    assert_eq!(mix_rows(&folded_right, &other_model_ood, gamma), mixed_w);
    assert_eq!(mix_rows(&other_tape, &other_tape_ood, gamma), mixed_t);
    assert_eq!(
        path(&translated, &other_tape, &other_model_ood, &other_tape_ood),
        qs
    );
    for q in qs {
        for (a, b) in [
            (&rows[0], &translated[0]),
            (&rows[1], &translated[1]),
            (&tape, &other_tape),
            (&model_ood, &other_model_ood),
            (&tape_ood, &other_tape_ood),
        ] {
            assert_eq!(eval(a, q), eval(b, q));
        }
    }
}
