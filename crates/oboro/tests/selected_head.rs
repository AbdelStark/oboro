use oboro::ir::{gather::PreHeadGather, head::HeadPlan, IrError};
use oboro::moe::{verify_subvocab_argmax_tournament, SubVocabArgmaxFold, Vocabulary};
use oboro::Ext12M31 as F;
use std::cell::Cell;

#[test]
fn selected_hidden_state_drives_one_weight_scan_and_streaming_greedy_choice() {
    let rows = 1_024;
    let selected = 733;
    let mut hidden = [-3i16, 1, -2].repeat(rows);
    hidden[3 * selected..3 * selected + 3].copy_from_slice(&[3, -1, 2]);
    let gather = PreHeadGather::new(rows, &[selected as u32]).unwrap();
    let checked = gather.gather_rows(&hidden, 3).unwrap();
    assert_eq!(checked, [3, -1, 2]);
    for (row, expected) in [(selected, F::ONE), (selected + 1, F::ZERO)] {
        let msb_first: Vec<_> = (0..10)
            .rev()
            .map(|bit| F::from_i64(((row >> bit) & 1) as i64))
            .collect();
        assert_eq!(gather.selector(&msb_first, &[]).unwrap(), expected);
    }

    for model in [Vocabulary::Llama3_8B, Vocabulary::Maverick] {
        let size = model.size();
        let tied = [63, 65_536 + 63, size - 1];
        let mut fold = SubVocabArgmaxFold::new(model);
        let mut visited = 0;
        let cell_reads = Cell::new(0);
        let weights = (0..size)
            .flat_map(|id| {
                if tied.contains(&id) {
                    [9i8, -10, 11]
                } else {
                    [(id % 5) as i8 - 2, -1, -1]
                }
            })
            .inspect(|_| cell_reads.set(cell_reads.get() + 1));
        let plan = HeadPlan::new(model, 1).unwrap();
        plan.try_for_each_projection::<IrError>(&checked, 3, weights, |id, dots| {
            assert_eq!(id, visited);
            visited += 1;
            let expected = if tied.contains(&id) {
                59
            } else {
                3 * ((id % 5) as i64 - 2) - 1
            };
            assert_eq!(dots, [expected]);
            // These fixture dots are exact signed-16 logits.
            fold.push(i16::try_from(dots[0]).unwrap()).unwrap();
            Ok(())
        })
        .unwrap();
        assert_eq!((visited, cell_reads.get()), (size, size * 3));
        let choice = fold.finish().unwrap();
        assert_eq!((choice.token, choice.max_logit), (63, 59));
        verify_subvocab_argmax_tournament(size, &choice.chunks, choice.token, choice.max_logit)
            .unwrap();
    }
}

#[test]
fn checked_head_tiles_cover_real_rows_and_keep_padded_domains_within_thirty_bits() {
    let chunk = 1usize << 16;
    for model in [Vocabulary::Llama3_8B, Vocabulary::Maverick] {
        let chunks = model.padded() / chunk;
        for (rows, tiles_per_chunk) in [(16_384, 1), (16_385, 2), (1 << 20, 64)] {
            let plan = HeadPlan::new(model, rows).unwrap();
            let mut covered = vec![0; chunks];
            let mut count = 0;
            for tile in plan.tiles() {
                let vocab = tile.vocabulary_rows();
                let checked = tile.checked_rows();
                let high = vocab.start / chunk;
                assert!(high < chunks);
                assert_eq!(vocab, high * chunk..((high + 1) * chunk).min(model.size()));
                assert_eq!(checked.start, covered[high]);
                assert_eq!(checked.len(), (rows - covered[high]).min(16_384));
                covered[high] = checked.end;
                assert_eq!(
                    tile.logit_vars(),
                    16 + checked.len().next_power_of_two().ilog2()
                );
                assert!(tile.logit_vars() <= 30);
                count += 1;
            }
            assert_eq!(covered, vec![rows; chunks]);
            assert_eq!(count, tiles_per_chunk * chunks);
        }
    }
}
