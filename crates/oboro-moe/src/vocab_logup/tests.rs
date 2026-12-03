use super::*;
type F = Ext12M31;

const VOCABULARIES: [Vocabulary; 2] = [Vocabulary::Llama3_8B, Vocabulary::Maverick];

#[test]
fn weighted_multiplicities_and_chunk_residues_match_an_independent_basis() {
    let point = [F::from_i64(2), F::W, F::from_i64(-3)];
    for vocabulary in VOCABULARIES {
        let last = (vocabulary.size() - 1) as u32;
        // Same low16 in different chunks, repeated IDs and a missing eighth row.
        let tokens = [last, 65_535, 65_536, 0, last, 65_536, 1];
        let mut expected = vec![F::ZERO; vocabulary.padded()];
        for (t, &token) in tokens.iter().enumerate() {
            let weight = point.iter().enumerate().fold(F::ONE, |product, (bit, &r)| {
                product * if t >> bit & 1 == 0 { F::ONE - r } else { r }
            });
            expected[token as usize] += weight;
        }
        assert_eq!(
            public_vocab_multiplicities(vocabulary, &tokens, &point).unwrap(),
            expected
        );
        check_public_vocab_logup(vocabulary, &tokens, &point, &expected).unwrap();

        // Comparing only a sum over all high chunks would miss this change.
        expected[1] += F::ONE;
        expected[CHUNK + 1] -= F::ONE;
        assert_eq!(
            check_public_vocab_logup(vocabulary, &tokens, &point, &expected),
            Err(MoeError::PushforwardResidueMismatch)
        );
    }
}

#[test]
fn actual_windows_just_above_each_crossover_check_every_high_chunk() {
    for vocabulary in VOCABULARIES {
        let chunks = vocabulary.padded() / CHUNK;
        let count = vocabulary.shout_max_tokens() + 1;
        let tokens: Vec<u32> = (0..count)
            .map(|t| ((t % chunks) * CHUNK + (t % 37)) as u32)
            .collect();
        let bits = count.next_power_of_two().ilog2() as usize;
        let point = vec![F::from_i64(2); bits];
        let claimed = public_vocab_multiplicities(vocabulary, &tokens, &point).unwrap();
        check_public_vocab_logup(vocabulary, &tokens, &point, &claimed).unwrap();
    }
}

#[test]
fn all_low16_poles_are_excluded_and_one_inversion_covers_both_sources() {
    // Neither occurrence nor a nonzero coefficient is required for a pole.
    for low in 0..CHUNK {
        assert!(matches!(
            low_inverses(F::from_i64(low as i64), &[], &[]),
            Err(MoeError::VocabLookupPole)
        ));
    }
    let mut claims = vec![F::ZERO; 2 * CHUNK];
    claims[CHUNK + 321] = F::ONE;
    for alpha in [F::from_i64(CHUNK as i64), F::W + F::ONE] {
        let inverses = low_inverses(alpha, &[9, 65_535, 65_536 + 9], &claims).unwrap();
        for low in [9, 321, 65_535] {
            assert_eq!(
                inverses[low],
                (alpha - F::from_i64(low as i64)).inv().unwrap()
            );
        }
        assert_eq!(inverses[0], F::ZERO);
    }
}

#[test]
fn token_order_point_and_each_chunk_bind_the_shared_challenge() {
    let v = Vocabulary::Maverick;
    let tokens = [0, 65_536];
    let point = [F::W];
    let mut claims = public_vocab_multiplicities(v, &tokens, &point).unwrap();
    let alpha = lookup_challenge(v, &tokens, &point, &claims).unwrap();
    assert_ne!(
        alpha,
        lookup_challenge(v, &[65_536, 0], &point, &claims).unwrap()
    );
    assert_ne!(
        alpha,
        lookup_challenge(v, &tokens, &[F::ONE], &claims).unwrap()
    );
    let mut changed = Vec::new();
    for h in 0..4 {
        let i = h * CHUNK + 535;
        claims[i] = F::ONE;
        let new_alpha = lookup_challenge(v, &tokens, &point, &claims).unwrap();
        assert_ne!(new_alpha, alpha);
        assert!(!changed.contains(&new_alpha));
        changed.push(new_alpha);
        claims[i] = F::ZERO;
    }
}

#[test]
fn admission_enforces_exact_model_bounds_table_shape_and_window() {
    for (v, final_len) in [
        (Vocabulary::Llama3_8B, 62_720),
        (Vocabulary::Maverick, 5_440),
    ] {
        let last_high_start = (v.padded() - CHUNK) as u32;
        let last = last_high_start + final_len - 1;
        let mut claims = public_vocab_multiplicities(v, &[last], &[]).unwrap();
        assert_eq!(claims[last as usize], F::ONE);
        check_public_vocab_logup(v, &[last], &[], &claims).unwrap();
        for id in [last + 1, v.padded() as u32, u32::MAX] {
            assert_eq!(
                public_vocab_multiplicities(v, &[id], &[]),
                Err(MoeError::TokenOutOfVocabulary)
            );
            assert_eq!(
                check_public_vocab_logup(v, &[id], &[], &claims),
                Err(MoeError::TokenOutOfVocabulary)
            );
        }
        claims[v.size()] = F::ONE;
        assert_eq!(
            check_public_vocab_logup(v, &[last], &[], &claims),
            Err(MoeError::PushforwardResidueMismatch)
        );
        assert_eq!(
            check_public_vocab_logup(v, &[0], &[], &claims[..CHUNK]),
            Err(MoeError::InvalidPushforwardGeometry)
        );
        assert_eq!(
            validate_tokens(v, &[], &[]),
            Err(MoeError::InvalidPushforwardGeometry)
        );
        assert_eq!(
            validate_tokens(v, &[0, 0, 0], &[F::ONE]),
            Err(MoeError::InvalidPushforwardGeometry)
        );
    }
    let large = vec![0; MAX_TOKENS + 1];
    let point = [F::ZERO; 20];
    validate_tokens(Vocabulary::Maverick, &large[..MAX_TOKENS], &point).unwrap();
    assert_eq!(
        validate_tokens(Vocabulary::Maverick, &large, &point),
        Err(MoeError::InvalidPushforwardGeometry)
    );
}
