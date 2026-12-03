use oboro_core::{Ext12M31 as F, M31};
use oboro_moe::{router::MoeError, shout::ShoutD2Witness};

// Collapse adjacent pairs rather than using the witness's product-of-basis formula.
fn interpolate(mut table: Vec<F>, point: &[F]) -> F {
    for &r in point {
        table = table
            .chunks_exact(2)
            .map(|pair| pair[0] + r * (pair[1] - pair[0]))
            .collect();
    }
    assert_eq!(table.len(), 1);
    table[0]
}

#[test]
fn weighted_selectors_match_dense_coefficients_at_extension_points() {
    let point = std::array::from_fn(|bit| F::W + F::from_i64(bit as i64 - 2));
    for tokens in [1, 68, 69] {
        let winners: Vec<_> = (0..tokens)
            .map(|t| [127, 8, 63, 0, 7, 64, 127][t % 7])
            .collect();
        let weights: Vec<_> = (0..tokens)
            .map(|t| F::W + F::from_i64(t as i64 - 2))
            .collect();
        let witness = ShoutD2Witness::from_winners(&winners).unwrap();
        witness.validate(&winners).unwrap();
        assert_eq!(
            witness.sel_hi.len() * 16 + witness.sel_lo.len() * 8,
            24 * tokens
        );
        let mles = witness.selector_mles(&winners, &point).unwrap();
        for (t, (hi, lo)) in mles.into_iter().enumerate() {
            assert_eq!(
                hi,
                interpolate(witness.sel_hi[t].map(F::from_m31).into(), &point[3..])
            );
            assert_eq!(
                lo,
                interpolate(witness.sel_lo[t].map(F::from_m31).into(), &point[..3])
            );
        }
        let dense: [F; 128] = std::array::from_fn(|e| {
            winners
                .iter()
                .zip(&weights)
                .filter(|(&winner, _)| winner == e)
                .fold(F::ZERO, |sum, (_, &weight)| sum + weight)
        });
        assert_eq!(
            witness
                .verify_public_pushforward(&winners, &weights, &point, &dense)
                .unwrap(),
            interpolate(dense.to_vec(), &point)
        );
    }
}

#[test]
fn all_expert_indices_use_low_three_then_high_four_coordinates() {
    for e in 0..128 {
        let point = std::array::from_fn(|bit| F::from_i64(((e >> bit) & 1) as i64));
        let witness = ShoutD2Witness::from_winners(&[e]).unwrap();
        assert_eq!(
            witness.selector_mles(&[e], &point).unwrap(),
            [(F::ONE, F::ONE)]
        );
    }
}

#[test]
fn validates_field_bits_hamming_weights_and_independently_expected_winner() {
    let make = || ShoutD2Witness::from_winners(&[8]).unwrap();
    let mut non_binary = make();
    non_binary.sel_hi[0][1] = M31::new(2);
    let mut empty = make();
    empty.sel_lo[0].fill(M31::ZERO);
    let mut two_hot = make();
    two_hot.sel_hi[0][10] = M31::ONE;
    let other_winner = ShoutD2Witness::from_winners(&[9]).unwrap();
    for invalid in [non_binary, empty, two_hot, other_winner] {
        assert!(matches!(
            invalid.validate(&[8]),
            Err(MoeError::InvalidShoutSelector)
        ));
        assert!(matches!(
            invalid.selector_mles(&[8], &[F::ZERO; 7]),
            Err(MoeError::InvalidShoutSelector)
        ));
    }
}

#[test]
fn rejects_invalid_branch_shapes_and_inconsistent_public_coefficients() {
    for tokens in [0, 70, 71] {
        assert!(matches!(
            ShoutD2Witness::from_winners(&vec![0; tokens]),
            Err(MoeError::InvalidPushforwardGeometry)
        ));
    }
    assert!(matches!(
        ShoutD2Witness::from_winners(&[128]),
        Err(MoeError::WinnerOutOfRange { .. })
    ));
    let mut witness = ShoutD2Witness::from_winners(&[0, 0]).unwrap();
    let weights = [F::ONE, -F::ONE];
    let point = [F::ZERO; 7];
    let mut dense = [F::ZERO; 128];
    assert_eq!(
        witness
            .verify_public_pushforward(&[0, 0], &weights, &point, &dense)
            .unwrap(),
        F::ZERO
    );
    // At the Boolean point e=0, expert 127 has zero coefficient in the evaluation.
    // Checking the whole public vector also detects differences at that expert.
    dense[127] = F::ONE;
    assert!(matches!(
        witness.verify_public_pushforward(&[0, 0], &weights, &point, &dense),
        Err(MoeError::PushforwardResidueMismatch)
    ));
    assert!(matches!(
        witness.verify_public_pushforward(&[0, 0], &weights[..1], &point, &dense),
        Err(MoeError::InvalidPushforwardGeometry)
    ));
    witness.sel_lo.pop();
    assert!(matches!(
        witness.validate(&[0, 0]),
        Err(MoeError::InvalidPushforwardGeometry)
    ));
}
