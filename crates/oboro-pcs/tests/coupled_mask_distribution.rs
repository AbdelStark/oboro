//! RFC-0004 §2 joint distribution of selected MF-2 observables over F_5.
//! Each digit contributes one claim, one data coefficient of its coupled fold,
//! and its claim-blind coefficient in the OOD-masked U row. Each digit's tail
//! uses its own independent tape. Other U coefficients, PCS openings, and
//! the rest of the transcript are outside this projection.

use oboro_core::{Ext12M31, Ext16M31, ExtensionField, M31};
use oboro_pcs::combine_coupled_u1_row;

const P: usize = 5;
const ZERO_DIGITS: [[i64; 2]; 2] = [[0, 0], [0, 0]];
const ACTIVE_DIGITS: [[i64; 2]; 2] = [[4, 0], [0, -1]];

fn f5(value: i64) -> usize {
    value.rem_euclid(P as i64) as usize
}

// Evaluate the production row fold on integer lifts. With r_k=2 and r_y=2,
// every result fits in the centered M31 interval, so its F_5 residue can be
// obtained from that small integer. Use the same lifts in both production towers.
fn fold<F: ExtensionField>(rows: &[[M31; 2]; 2], mask: [i64; 2]) -> Vec<F> {
    combine_coupled_u1_row(
        rows,
        &[F::from_i64(-1), F::from_i64(2)],
        &mask.map(F::from_i64),
        F::from_i64(2),
    )
    .unwrap()
}

fn checked_fold(digit: [i64; 2], psc: i64, [rv0, rv1, rv_psc]: [i64; 3]) -> [usize; 2] {
    let rows = [[digit[0], rv0], [digit[1], rv1]].map(|row| row.map(M31::from_i64));
    let mask = [psc, rv_psc];
    let expected = [
        -digit[0] + 2 * digit[1] + 2 * psc,
        -rv0 + 2 * rv1 + 2 * rv_psc,
    ];
    let ext12 = fold::<Ext12M31>(&rows, mask);
    assert_eq!(ext12, expected.map(Ext12M31::from_i64));
    assert_eq!(
        fold::<Ext16M31>(&rows, mask),
        expected.map(Ext16M31::from_i64)
    );
    core::array::from_fn(|i| f5(ext12[i].to_m31_limbs()[0].to_centered_i64()))
}

fn joint_counts(digits: [[i64; 2]; 2]) -> Vec<u32> {
    let claims = digits.map(|[a, b]| a + 2 * b); // Public weight row [1, 2].
    assert_eq!(claims[0] + 2 * claims[1], 0); // Same public combined claim at beta=2.

    let coupled = digits.map(|digit| {
        core::array::from_fn::<_, P, _>(|mask| checked_fold(digit, mask as i64, [1, 3, 0])[0])
    });

    // Each digit has three independent tape words but shares its claim blind
    // between its digit claim and its U slot. Encode all 125 local views first,
    // then count their Cartesian product without repeating the field operations.
    let digit_views = [0, 1].map(|g| {
        let mut views = Vec::with_capacity(P.pow(3));
        for blind in 0..P {
            let claim = (f5(claims[g]) + blind) % P;
            for digit_fold in coupled[g] {
                for ood in 0..P {
                    let u_slot = (blind + 3 * ood) % P; // Fixed nonzero gamma=3.
                    views.push((claim * P + digit_fold) * P + u_slot);
                }
            }
        }
        views
    });
    let mut counts = vec![0; P.pow(6)];
    for &first in &digit_views[0] {
        for &second in &digit_views[1] {
            counts[first * P.pow(3) + second] += 1;
        }
    }
    counts
}

#[test]
fn fresh_masks_give_identical_joint_counts_for_zero_and_active_digits() {
    let zero = joint_counts(ZERO_DIGITS);
    let active = joint_counts(ACTIVE_DIGITS);
    // Each of the 5^6 joint observations occurs exactly once for each witness.
    assert!(zero.iter().zip(&active).all(|(&a, &b)| a == 1 && a == b));
}

#[test]
fn independent_tail_tapes_give_uniform_coupled_tail_coefficients() {
    // At fixed public challenges the message fold uses only message masks.
    // The tail fold uses only its three fresh tail scalars. Each digit gets
    // an independent triple, so the joint counts factor into the message-view
    // counts times one tail histogram per digit.
    for digit in [ZERO_DIGITS[0], ACTIVE_DIGITS[0], ACTIVE_DIGITS[1]] {
        let mut counts = [0; P];
        for rv0 in 0..5 {
            for rv1 in 0..5 {
                for rv_psc in 0..5 {
                    let [_, tail] = checked_fold(digit, 3, [rv0, rv1, rv_psc]);
                    counts[tail] += 1;
                }
            }
        }
        assert_eq!(counts, [P * P; P]);
    }
}

#[test]
fn data_fold_alone_distinguishes_the_two_witnesses() {
    // At r_k=2 the data-only coefficient is -d[0] + 2*d[1].
    // Omitting the PSC term would leave these distinct deterministic points.
    assert_eq!(ZERO_DIGITS.map(|[a, b]| f5(-a + 2 * b)), [0, 0]);
    assert_eq!(ACTIVE_DIGITS.map(|[a, b]| f5(-a + 2 * b)), [1, 3]);
}
