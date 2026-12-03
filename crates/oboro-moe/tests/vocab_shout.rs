use oboro_core::{Ext12M31 as F, M31};
use oboro_moe::{vocab_shout::VocabShoutD3Witness, MoeError, Vocabulary};
use Vocabulary::{Llama3_8B, Maverick};

#[test]
fn weighted_selector_matches_independent_vocabulary_basis() {
    for model in [Llama3_8B, Maverick] {
        let last = (model.size() - 1) as u32;
        let tokens = [0, 63, 64, 4095, 4096, 65_535, 65_536, last, last];
        let weights = std::array::from_fn::<_, 9, _>(|t| F::W + F::from_i64(t as i64 - 4));
        let point: Vec<_> = (0..model.bits())
            .map(|bit| F::W + F::from_i64(bit as i64))
            .collect();
        let witness = VocabShoutD3Witness::from_tokens(model, &tokens).unwrap();
        let expected = tokens
            .iter()
            .zip(weights)
            .fold(F::ZERO, |sum, (&id, weight)| {
                let term = point.iter().enumerate().fold(weight, |p, (bit, &r)| {
                    p * if id & (1 << bit) != 0 { r } else { F::ONE - r }
                });
                sum + term
            });
        assert_eq!(
            witness
                .weighted_selector_mle(model, &tokens, &weights, &point)
                .unwrap(),
            expected
        );
    }
}

#[test]
fn last_real_digits_and_every_maverick_tail_token_are_representable() {
    for (model, high, tail_len) in [(Llama3_8B, 31, 1280), (Maverick, 49, 1344)] {
        assert_eq!(4096 * high + tail_len, model.size());
        let start = 4096 * high;
        let tokens: Vec<u32> = [start - 1, start]
            .into_iter()
            .chain(model.size() - 64..model.size())
            .map(|id| id as u32)
            .collect();
        let witness = VocabShoutD3Witness::from_tokens(model, &tokens).unwrap();
        witness.validate(model, &tokens).unwrap();
        for (t, &token) in tokens.iter().enumerate() {
            let token = token as usize;
            assert_eq!(witness.d0[t][token % 64], M31::ONE);
            assert_eq!(witness.d1[t][(token / 64) % 64], M31::ONE);
            assert_eq!(
                witness.d2[t * (model.padded() / 4096) + token / 4096],
                M31::ONE
            );
        }
        for invalid in [
            model.size(),
            model.size() + 1,
            (high + 1) * 4096,
            model.padded() - 1,
            model.padded(),
            u32::MAX as usize,
        ] {
            assert!(matches!(
                VocabShoutD3Witness::from_tokens(model, &[invalid as u32]),
                Err(MoeError::TokenOutOfVocabulary)
            ));
            if invalid < model.padded() {
                let mut witness = VocabShoutD3Witness::from_tokens(model, &[0]).unwrap();
                witness.d0[0].fill(M31::ZERO);
                witness.d1[0].fill(M31::ZERO);
                witness.d2.fill(M31::ZERO);
                witness.d0[0][invalid % 64] = M31::ONE;
                witness.d1[0][invalid / 64 % 64] = M31::ONE;
                witness.d2[invalid / 4096] = M31::ONE;
                assert!(matches!(
                    witness.validate(model, &[0]),
                    Err(MoeError::TokenOutOfVocabulary)
                ));
            }
        }
    }
}

#[test]
fn rejects_malformed_rows_and_independently_mismatched_tokens() {
    let make = || VocabShoutD3Witness::from_tokens(Maverick, &[9]).unwrap();
    let mut non_bit = make();
    non_bit.d0[0][9] = M31::TWO;
    let mut two_hot = make();
    two_hot.d1[0][41] = M31::ONE;
    let mut zero_hot = make();
    zero_hot.d2.fill(M31::ZERO);
    let wrong = VocabShoutD3Witness::from_tokens(Maverick, &[10]).unwrap();
    for invalid in [non_bit, two_hot, zero_hot, wrong] {
        assert!(matches!(
            invalid.validate(Maverick, &[9]),
            Err(MoeError::InvalidVocabSelector)
        ));
        assert!(matches!(
            invalid.weighted_selector_mle(Maverick, &[9], &[F::ONE], &[F::ZERO; 18]),
            Err(MoeError::InvalidVocabSelector)
        ));
    }
    let mut short = make();
    short.d2.pop();
    assert!(matches!(
        short.validate(Maverick, &[9]),
        Err(MoeError::InvalidPushforwardGeometry)
    ));
    let valid = make();
    assert!(matches!(
        valid.validate(Llama3_8B, &[9]),
        Err(MoeError::InvalidPushforwardGeometry)
    ));
    assert!(valid
        .weighted_selector_mle(Maverick, &[9], &[], &[F::ZERO; 18])
        .is_err());
    assert!(valid
        .weighted_selector_mle(Maverick, &[9], &[F::ONE], &[F::ZERO; 17])
        .is_err());
}

#[test]
fn allocates_exact_cell_counts_at_real_short_window_crossovers() {
    for (model, max_t, cells_per_token) in [(Llama3_8B, 10_147, 160), (Maverick, 16_822, 192)] {
        assert!(matches!(
            VocabShoutD3Witness::from_tokens(model, &[]),
            Err(MoeError::InvalidPushforwardGeometry)
        ));
        let mut tokens = vec![(model.size() - 1) as u32; max_t];
        let witness = VocabShoutD3Witness::from_tokens(model, &tokens).unwrap();
        assert_eq!(
            64 * (witness.d0.len() + witness.d1.len()) + witness.d2.len(),
            cells_per_token * max_t
        );
        witness.validate(model, &tokens).unwrap();
        tokens.push(0);
        assert!(matches!(
            VocabShoutD3Witness::from_tokens(model, &tokens),
            Err(MoeError::InvalidPushforwardGeometry)
        ));
    }
}
