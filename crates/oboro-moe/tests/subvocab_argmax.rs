use oboro_core::M31;
use oboro_moe::{
    verify_subvocab_argmax_tournament, MoeError, PublicSubVocabArgmax, SubVocabArgmaxFold,
    Vocabulary,
};

const WIDTH: usize = 1 << 16;
const MODELS: [Vocabulary; 2] = [Vocabulary::Llama3_8B, Vocabulary::Maverick];

#[test]
fn signed_endpoints_and_ties_agree_with_first_maximum_in_flat_order() {
    for model in MODELS {
        let last = model.size() - 1;
        for maxima in [
            vec![],
            vec![1, 2, WIDTH, last],
            vec![WIDTH - 1, WIDTH],
            vec![WIDTH, WIDTH + 1, last],
            vec![last],
        ] {
            let scores = (0..model.size()).map(|i| {
                if maxima.contains(&i) {
                    i16::MAX
                } else {
                    i16::MIN
                }
            });
            let expected = maxima.first().copied().unwrap_or(0) as u32;
            let peak = if maxima.is_empty() {
                i16::MIN
            } else {
                i16::MAX
            };
            let mut observed = 0;
            let actual =
                PublicSubVocabArgmax::from_scores(model, scores.clone().inspect(|_| observed += 1))
                    .unwrap();
            assert_eq!(observed, model.size());
            assert_eq!((actual.token, actual.max_logit), (expected, peak));
            for (i, chunk) in actual.chunks.iter().enumerate() {
                let first_max = maxima.iter().find(|id| **id / WIDTH == i).copied();
                assert_eq!(
                    chunk.local_argmax_idx,
                    first_max.map_or(0, |id| (id % WIDTH) as u16)
                );
                assert_eq!(
                    chunk.local_max_logit,
                    first_max.map_or(i16::MIN, |_| i16::MAX)
                );
            }
            verify_subvocab_argmax_tournament(model.size(), &actual.chunks, expected, peak)
                .unwrap();
            actual.verify_against_scores(model, scores).unwrap();
        }
    }
}

#[test]
fn all_chunk_claims_require_order_and_physical_rows() {
    for model in MODELS {
        let claims =
            PublicSubVocabArgmax::from_scores(model, std::iter::repeat(0).take(model.size()))
                .unwrap();
        let verify =
            |chunks: &[_], token| verify_subvocab_argmax_tournament(model.size(), chunks, token, 0);
        let mut chunks = claims.chunks.clone();
        let last = chunks.len() - 1;
        chunks[last].local_argmax_idx = (model.size() % WIDTH) as u16;
        assert_eq!(verify(&chunks, 0), Err(MoeError::TokenOutOfVocabulary));
        chunks[last].local_argmax_idx -= 1;
        verify(&chunks, 0).unwrap();
        assert_eq!(
            verify(&chunks, model.size() as u32),
            Err(MoeError::TokenOutOfVocabulary)
        );
        assert_eq!(
            verify(&chunks[..last], 0),
            Err(MoeError::InvalidSubVocabArgmax)
        );
        chunks.swap(0, 1);
        assert_eq!(verify(&chunks, 0), Err(MoeError::InvalidSubVocabArgmax));
        assert_eq!(
            verify_subvocab_argmax_tournament(model.size() + 1, &claims.chunks, 0, 0),
            Err(MoeError::InvalidSubVocabArgmax)
        );
    }
}

#[test]
fn source_checks_losing_chunks_and_both_boolean_and_semantic_selector_constraints() {
    let model = Vocabulary::Maverick;
    let scores = (0..model.size()).map(|i| match i / WIDTH {
        0 => -10,
        1 => 0,
        2 => -1,
        _ => i16::MAX,
    });
    let honest = PublicSubVocabArgmax::from_scores(model, scores.clone()).unwrap();
    assert_eq!(honest.win_bits, [M31::ONE, M31::ZERO, M31::ONE]);
    for bit in [M31::ONE + M31::ONE, M31::ZERO] {
        let mut changed = honest.clone();
        changed.win_bits[0] = bit;
        assert_eq!(
            changed.verify_against_scores(model, scores.clone()),
            Err(MoeError::InvalidSubVocabArgmax)
        );
    }
    let mut missing = honest.clone();
    missing.win_bits.pop();
    assert_eq!(
        missing.verify_against_scores(model, scores.clone()),
        Err(MoeError::InvalidSubVocabArgmax)
    );
    for (index, logit) in [(0, -2), (1, -1)] {
        let mut changed = honest.clone();
        changed.chunks[2].local_argmax_idx = index;
        changed.chunks[2].local_max_logit = logit;
        verify_subvocab_argmax_tournament(
            model.size(),
            &changed.chunks,
            honest.token,
            honest.max_logit,
        )
        .unwrap();
        assert_eq!(
            changed.verify_against_scores(model, scores.clone()),
            Err(MoeError::InvalidSubVocabArgmax)
        );
    }
}

#[test]
fn streaming_fold_requires_exactly_the_physical_score_count() {
    let model = Vocabulary::Llama3_8B;
    assert_eq!(
        SubVocabArgmaxFold::new(model).finish(),
        Err(MoeError::InvalidSubVocabArgmax)
    );
    assert_eq!(
        PublicSubVocabArgmax::from_scores(model, std::iter::repeat(9).take(model.size() - 1)),
        Err(MoeError::InvalidSubVocabArgmax)
    );
    assert_eq!(
        PublicSubVocabArgmax::from_scores(model, std::iter::repeat(9).take(model.size() + 1)),
        Err(MoeError::InvalidSubVocabArgmax)
    );
    let mut fold = SubVocabArgmaxFold::new(model);
    for _ in 0..model.size() {
        fold.push(-27317).unwrap();
    }
    assert_eq!(fold.push(i16::MAX), Err(MoeError::InvalidSubVocabArgmax));
    let result = fold.finish().unwrap();
    assert_eq!((result.token, result.max_logit), (0, -27317));
    assert!(!format!("{result:?} {:?}", result.chunks).contains("-27317"));
}
