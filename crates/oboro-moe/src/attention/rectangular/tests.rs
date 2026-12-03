use super::*;
use crate::{IROPE_CHUNK_SIZE, KV_BLOCK_ALIGNMENT};

#[test]
fn single_query_count_distinguishes_absolute_and_tile_key_axes() {
    // At physical T_tot=131072 a single new query would leave a 131071-key
    // prior prefix. That is a mathematical shape, outside Section 0 admission.
    assert_eq!(
        rectangular_score_vars(Vocabulary::Llama3_8B, 1, 131072),
        Ok(22)
    );
    assert_eq!(
        rectangular_score_vars(Vocabulary::Maverick, 1, 131072),
        Ok(23)
    );
    assert!(matches!(
        RectangularAttentionPlan::new(Vocabulary::Llama3_8B, 0, 131071, 1),
        Err(MoeError::MisalignedKvBlockBoundary { .. })
    ));
    for (model, bits) in [(Vocabulary::Llama3_8B, 5), (Vocabulary::Maverick, 6)] {
        let plan = RectangularAttentionPlan::new(model, 3, 130048, 1).unwrap();
        assert_eq!(plan.total_keys(), 130049);
        assert_eq!(plan.total_keys().next_power_of_two(), 131072);
        assert_eq!(plan.score_vars(), bits + 17);
        assert_eq!(plan.query_rows(), 130048..130049);
        assert_eq!(plan.key_range_at(130048).unwrap(), 0..130049);
        assert_eq!(plan.tiles().count(), 128);
        for (i, tile) in plan.tiles().enumerate() {
            assert_eq!(tile.coord().q_block, 127);
            assert_eq!(tile.coord().k_block, i);
            assert_eq!(tile.query_rows(), 130048..130049);
            assert_eq!(tile.key_rows(), 1024 * i..(1024 * i + 1024).min(130049));
            let expected = if i == 127 { bits } else { bits + 10 };
            assert_eq!(tile.score_vars(), expected);
        }
    }
}

#[test]
fn streamed_intervals_equal_the_explicit_causal_pairs_on_dense_and_local_turns() {
    for (model, layer, prior, added) in [
        (Vocabulary::Llama3_8B, 0, 1024, 3),
        (Vocabulary::Maverick, 3, 8192, 3),
        (Vocabulary::Maverick, 0, 8192, 3),
        (Vocabulary::Llama3_8B, 31, 0, 7),
    ] {
        let plan = RectangularAttentionPlan::new(model, layer, prior, added).unwrap();
        let mut tiled = vec![Vec::<usize>::new(); added];
        for (q, keys) in plan.causal_rows() {
            tiled[q - prior].extend(keys);
        }
        for (local, got) in tiled.iter().enumerate() {
            let q = prior + local;
            let expected: Vec<_> = (0..prior + added)
                .filter(|&k| {
                    k <= q
                        && (model != Vocabulary::Maverick || layer % 4 == 3 || k / 8192 == q / 8192)
                })
                .collect();
            assert_eq!(got, &expected);
            assert_eq!(plan.key_range_at(q).unwrap().collect::<Vec<_>>(), expected);
        }
    }
}

#[test]
fn new_window_crosses_an_absolute_local_chunk_boundary_and_has_a_three_row_tail() {
    for (model, layer) in [
        (Vocabulary::Llama3_8B, 0),
        (Vocabulary::Maverick, 0),
        (Vocabulary::Maverick, 3),
    ] {
        let plan = RectangularAttentionPlan::new(model, layer, 7168, 1027).unwrap();
        assert_eq!(plan.query_rows(), 7168..8195);
        let local = model == Vocabulary::Maverick && layer == 0;
        // Check a disjoint cover on every physical query. Span endpoints fix the
        // entire key set without building the quadratic table.
        let mut next: Vec<_> = (7168..8195)
            .map(|q| if local && q >= 8192 { 8192 } else { 0 })
            .collect();
        for (q, keys) in plan.causal_rows() {
            assert_eq!(keys.start, next[q - 7168]);
            assert!(keys.end <= q + 1 && !keys.is_empty());
            next[q - 7168] = keys.end;
        }
        assert!(next.into_iter().eq(7169..8196));
        let tail = plan.tile(8, 8).unwrap();
        assert_eq!(
            (tail.query_rows(), tail.key_rows()),
            (8192..8195, 8192..8195)
        );
        assert_eq!(
            tail.score_vars(),
            if model == Vocabulary::Maverick { 10 } else { 9 }
        );
        assert_eq!(plan.tile(8, 7).is_err(), local);
        assert!(plan.tile(6, 0).is_err());
        assert!(plan.tile(7, 8).is_err());
        assert!(plan.tile(9, 8).is_err());
        assert!(plan.key_range_at(7167).is_err());
        assert!(plan.key_range_at(8195).is_err());
    }
}

#[test]
fn last_token_context_counts_and_larger_turns() {
    for (total, expected_cut) in [(131072, 3.37), (1048576, 3.91)] {
        let mut per_layer = [0usize; 48];
        for (layer, keys) in per_layer.iter_mut().enumerate() {
            let plan =
                RectangularAttentionPlan::new(Vocabulary::Maverick, layer, total - 1024, 1024)
                    .unwrap();
            assert_eq!(plan.score_vars(), 6 + 10 + total.ilog2());
            assert!(plan.tiles().all(|tile| tile.score_vars() <= 26));
            *keys = plan.key_range_at(total - 1).unwrap().len();
            assert_eq!(
                *keys,
                if layer % 4 == 3 {
                    total
                } else {
                    IROPE_CHUNK_SIZE
                }
            );
        }
        let ratio = (total * 48) as f64 / per_layer.iter().sum::<usize>() as f64;
        assert!((ratio - expected_cut).abs() < 0.005);
    }
}

#[test]
fn invalid_rectangles_fail_before_enumeration() {
    for (prior, added) in [(0, 0), (1 << 20, 1), (usize::MAX, 1), (1024, usize::MAX)] {
        assert!(RectangularAttentionPlan::new(Vocabulary::Llama3_8B, 0, prior, added).is_err());
    }
    assert!(RectangularAttentionPlan::new(Vocabulary::Maverick, 48, 0, 1).is_err());
    assert_eq!(
        RectangularAttentionPlan::new(Vocabulary::Maverick, 0, 1500, 1),
        Err(MoeError::MisalignedKvBlockBoundary {
            block_start_key: 1500,
            alignment: KV_BLOCK_ALIGNMENT
        })
    );
    for (query, keys) in [(0, 0), (0, 1), (2, 1), (1, usize::MAX)] {
        assert!(rectangular_score_vars(Vocabulary::Maverick, query, keys).is_err());
    }
}
