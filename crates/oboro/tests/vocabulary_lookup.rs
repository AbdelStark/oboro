use oboro::core::Sha512;
use oboro::moe::{PublicVocabularyLookup, VocabShoutD3Witness, Vocabulary};
use oboro::pcs::public_embedding::{
    prove_public_embedding, replay_public_embedding, PublicEmbeddingStatement,
};
use oboro::pcs::wire::eval_deg2_from_012;
use oboro::Ext12M31 as F;

fn basis(point: &[F], index: usize) -> F {
    point.iter().enumerate().fold(F::ONE, |value, (bit, &r)| {
        value
            * if index & (1 << bit) != 0 {
                r
            } else {
                F::ONE - r
            }
    })
}

#[test]
fn vocabulary_lookups_match_public_embedding_multiplicities_at_both_crossovers() {
    for (model, cutoff) in [
        (Vocabulary::Llama3_8B, 10_147usize),
        (Vocabulary::Maverick, 16_822),
    ] {
        let last = model.size() - 1;
        for count in [cutoff, cutoff + 1] {
            let tokens: Vec<u32> = (0..count)
                .map(|t| if t % 2 == 0 { 1 } else { last as u32 })
                .collect();
            let log_t = count.next_power_of_two().ilog2() as usize;
            let token_point = vec![F::from_i64(2); log_t];
            // At r_t = (2,...,2), each 1 bit contributes 2 and each 0 bit contributes -1.
            // Sum the integer weights over real positions only, independently of either lookup.
            let mut sums = [0i64; 2];
            for t in 0..count {
                let ones = t.count_ones() as usize;
                let weight = 1i64 << ones;
                sums[t % 2] += if (log_t - ones) % 2 == 0 {
                    weight
                } else {
                    -weight
                };
            }
            let [first_mass, last_mass] = sums.map(F::from_i64);
            let multiplicity_at =
                |point: &[F]| first_mass * basis(point, 1) + last_mass * basis(point, last);

            if model == Vocabulary::Llama3_8B && count == cutoff {
                // The complete physical public matrix has one hidden column. Its only
                // nonzero cells are 7 at token 1 and -11 at the last real token.
                let mut weights = vec![0i8; model.size()];
                weights[1] = 7;
                weights[last] = -11;
                let mut digest = Sha512::new();
                for &weight in &weights {
                    digest.update(&weight.to_le_bytes());
                }
                let expected_root = digest.finalize();
                let statement = PublicEmbeddingStatement {
                    model_root: expected_root,
                    vocabulary: model,
                    hidden_width: 1,
                    tokens,
                    token_point,
                    hidden_point: vec![],
                    claim: F::from_i64(7) * first_mass - F::from_i64(11) * last_mass,
                };
                let proof = prove_public_embedding(&statement, &weights).unwrap();
                let opening = replay_public_embedding(&statement, &proof).unwrap();
                assert_eq!(opening.model_root, expected_root);
                assert_eq!((opening.vocabulary, opening.hidden_width), (model, 1));
                assert!(opening.r_d.is_empty());
                assert_eq!(opening.r_v.len(), 17);
                let model_value = F::from_i64(7) * basis(&opening.r_v, 1)
                    - F::from_i64(11) * basis(&opening.r_v, last);
                assert_eq!(opening.value, model_value);

                let selectors = VocabShoutD3Witness::from_tokens(model, &statement.tokens).unwrap();
                let multiplicity = PublicVocabularyLookup::Shout(&selectors)
                    .evaluate(
                        model,
                        &statement.tokens,
                        &statement.token_point,
                        &opening.r_v,
                    )
                    .unwrap();
                assert_eq!(multiplicity, multiplicity_at(&opening.r_v));
                let terminal =
                    eval_deg2_from_012(proof.rounds.last().unwrap(), *opening.r_v.last().unwrap());
                assert_eq!(terminal, multiplicity * model_value);
            } else {
                let point: Vec<_> = (0..model.bits())
                    .map(|i| F::W + F::from_i64(i as i64))
                    .collect();
                let actual = if count == cutoff {
                    let selectors = VocabShoutD3Witness::from_tokens(model, &tokens).unwrap();
                    PublicVocabularyLookup::Shout(&selectors).evaluate(
                        model,
                        &tokens,
                        &token_point,
                        &point,
                    )
                } else {
                    let mut histogram = vec![F::ZERO; model.padded()];
                    histogram[1] = first_mass;
                    histogram[last] = last_mass;
                    PublicVocabularyLookup::MsbLogUp(&histogram).evaluate(
                        model,
                        &tokens,
                        &token_point,
                        &point,
                    )
                };
                assert_eq!(actual.unwrap(), multiplicity_at(&point));
            }
        }
    }
}
