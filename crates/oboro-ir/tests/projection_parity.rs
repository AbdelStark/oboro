//! Public numerical fixtures for a four-token integer head and a two-token BF16 head.

use oboro_ir::native_fp::{bf16_dot, verify_public_bf16_dot, Bf16Unary, NativeFpError};
use oboro_ir::DigitGrouping;

#[test]
fn public_four_token_integer_head_has_zero_drift_on_four_steps() {
    let weights: [[i8; 3]; 4] = [[0, 0, 0], [1, -1, 1], [-1, 1, 1], [0, 0, -1]];
    let activations = [[-300, -300, 0], [300, 300, 1], [-513, 257, -4], [0, 0, -1]];

    // Independent dense signed arithmetic for every vocabulary row and timestep.
    let reference = activations.map(|x| {
        weights.map(|w| {
            i64::from(x[0]) * i64::from(w[0])
                + i64::from(x[1]) * i64::from(w[1])
                + i64::from(x[2]) * i64::from(w[2])
        })
    });
    let serving_tokens = reference.map(|scores| {
        let max = scores.iter().max().unwrap();
        scores.iter().position(|v| v == max).unwrap()
    });
    assert_eq!(reference[0], [0, 0, 0, 0]);
    assert_eq!(reference[1], [0, 1, 1, -1]);
    assert_eq!(serving_tokens, [0, 1, 2, 3]);

    for grouping in [DigitGrouping::Grouped2, DigitGrouping::Grouped4] {
        let projected =
            |x: &[i32; 3]| weights.map(|w| grouping.contract(x, w).unwrap().recombine());
        let greedy = |scores: &[i128; 4]| {
            (1..scores.len()).fold(0, |winner, i| {
                if scores[i] > scores[winner] {
                    i
                } else {
                    winner
                }
            })
        };
        let mut token_differences = 0;
        for (t, x) in activations.iter().enumerate() {
            let scores = projected(x);
            assert_eq!(scores, reference[t].map(i128::from));
            token_differences += usize::from(greedy(&scores) != serving_tokens[t]);
        }
        assert_eq!(token_differences, 0);
        // A one-unit change breaks the second step's tie in favor of token 2.
        assert_eq!(greedy(&projected(&[299, 300, 1])), 2);
        assert_ne!(serving_tokens[1], 2);
    }
}

#[test]
fn public_two_token_bf16_head_checks_exact_linear_outputs_and_served_sigmoid_tolerance() {
    // The activation row is (1, 1/2).
    let x = [0x3f80, 0x3f00];
    // The weight rows use -2^-8 on both lanes, or zero on both lanes.
    let weights = [[0xbb80, 0xbb80], [0, 0]];
    // Exact real sums are -3/512 and 0, both exactly representable in BF16.
    let expected = [0xbbc0, 0];
    let projected = weights.map(|w| bf16_dot(&x, &w).unwrap().bits);
    assert_eq!(projected, expected);
    verify_public_bf16_dot(&x, &weights[0], expected[0], Some(246)).unwrap();
    assert_eq!(
        verify_public_bf16_dot(&x, &weights[0], expected[0] + 1, Some(246)),
        Err(NativeFpError::ClaimMismatch)
    );

    // For z=3/512, 1+z < exp(z) < 1/(1-z). Hence 1/2-sigmoid(-z)
    // lies in (3/2054,3/2042), strictly between 1/1024 and 1/512.
    // The served values 1/2−1/512 and 1/2 thus both fit half their own
    // binade's spacing. The second logit's sigmoid(0) is exactly 1/2.
    let served_low = [0x3eff, 0x3f00];
    let served_high = [0x3f00, 0x3f00];
    Bf16Unary::Sigmoid
        .check_rows(&projected, &served_low)
        .unwrap();
    Bf16Unary::Sigmoid
        .check_rows(&projected, &served_high)
        .unwrap();
    assert_eq!(
        Bf16Unary::Sigmoid.check_rows(&projected, &[0x3efe, 0x3f00]),
        Err(NativeFpError::EnclosureMismatch)
    );
    // All four served values are positive, so their unsigned BF16 encodings
    // have real-value order. Lowest-ID greedy selection changes on the tie.
    let greedy = |y: [u16; 2]| usize::from(y[1] > y[0]);
    assert_eq!((greedy(served_low), greedy(served_high)), (1, 0));
}
