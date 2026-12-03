use super::*;
use oboro_core::Ext12M31 as F;

// Pairwise interpolation of a full Boolean table. The first point coordinate
// folds adjacent entries (the least significant bit).
fn interpolate(mut table: Vec<F>, point: &[F]) -> F {
    assert_eq!(table.len(), 1 << point.len());
    for &r in point {
        for i in 0..table.len() / 2 {
            table[i] = table[2 * i] + r * (table[2 * i + 1] - table[2 * i]);
        }
        table.truncate(table.len() / 2);
    }
    table[0]
}

#[test]
fn three_tiles_match_monolithic_score_contractions_at_2048_for_both_ratios() {
    // One dense Q/K dot-product component. All 2,098,176 causal pairs and
    // all physical heads contribute to the row sums; feature components add linearly.
    const T: usize = 2048;
    let kv: Vec<[i32; 8]> = (0..T)
        .map(|key| std::array::from_fn(|g| ((key * (g + 3) + key / 11 + 13 * g) % 61) as i32 - 28))
        .collect();
    let query_at = |row: usize, h: usize| ((row * (h + 7) + h / 2) % 97) as i64 - 43;
    for (model, heads, ratio) in [
        (Vocabulary::Llama3_8B, 32usize, 4),
        (Vocabulary::Maverick, 40, 5),
    ] {
        let graph = AttentionTileGraph::new(model, 0, T).unwrap();
        let rh: Vec<_> = (0..heads.next_power_of_two().ilog2())
            .map(|b| F::W + F::from_i64(i64::from(b) - 2))
            .collect();
        let mut tiled = vec![vec![0i64; heads]; T];
        let mut evaluations = [F::ZERO; 4];
        let samples = [0, 1023, 1024, 2047];
        let mut pairs = 0;
        for (_, row, keys) in graph.causal_rows() {
            pairs += keys.len();
            let mut subtotal = [0i64; 8];
            for group_key in &kv[keys] {
                for (sum, &x) in subtotal.iter_mut().zip(group_key) {
                    *sum += i64::from(x);
                }
            }
            for h in 0..heads {
                tiled[row][h] += query_at(row, h) * subtotal[kv_group_for_head(model, h).unwrap()];
            }
            if let Some(sample) = samples.iter().position(|&i| i == row) {
                let queries: Vec<_> = (0..heads).map(|h| F::from_i64(query_at(row, h))).collect();
                evaluations[sample] +=
                    gqa_broadcast_product(model, &rh, &queries, &subtotal.map(F::from_i64))
                        .unwrap();
            }
        }
        assert_eq!(pairs, T * (T + 1) / 2);

        // Independent streaming monolithic reference with inclusive keys 0..=row.
        let mut prefix = [0i64; 8];
        for row in 0..T {
            for (g, key) in kv[row].iter().enumerate() {
                prefix[g] += i64::from(*key);
            }
            let direct: Vec<_> = (0..heads)
                .map(|h| query_at(row, h) * prefix[h / ratio])
                .collect();
            assert_eq!(tiled[row], direct);
            if let Some(sample) = samples.iter().position(|&i| i == row) {
                let mut padded: Vec<_> = direct.into_iter().map(F::from_i64).collect();
                padded.resize(heads.next_power_of_two(), F::ZERO);
                assert_eq!(evaluations[sample], interpolate(padded, &rh));
            }
        }
    }
}

#[test]
fn one_diagonal_relation_matches_the_dense_multilinear_table() {
    // Interpolate the two low bits and the top bit on each axis. The other
    // seven bits are zero, so the top coordinate tests comparison precedence.
    let mut q = [F::ZERO; 10];
    let mut k = [F::ZERO; 10];
    q[0] = F::W;
    q[1] = F::from_i64(5);
    q[9] = F::from_i64(-7);
    k[0] = F::from_i64(8);
    k[1] = -F::W;
    k[9] = F::from_i64(4);
    let at = |i: usize| i % 4 + 512 * (i / 4);
    let rows = (0..8)
        .map(|qi| {
            let entries = (0..8)
                .map(|ki| if at(ki) <= at(qi) { F::ONE } else { F::ZERO })
                .collect();
            interpolate(entries, &[k[0], k[1], k[9]])
        })
        .collect();
    let expected = interpolate(rows, &[q[0], q[1], q[9]]);
    let graph = AttentionTileGraph::new(Vocabulary::Llama3_8B, 31, 2048).unwrap();
    for b in 0..2 {
        assert_eq!(
            graph
                .causal_factor(&graph.tile(b, b).unwrap(), &q, &k)
                .unwrap(),
            expected
        );
    }
    assert_eq!(
        graph
            .causal_factor(&graph.tile(1, 0).unwrap(), &q, &k)
            .unwrap(),
        F::ONE
    );
}

#[test]
fn geometry_and_gqa_padding_are_checked() {
    let v = Vocabulary::Maverick;
    for (layer, tokens) in [(48, 1), (0, 0), (0, (1 << 20) + 1)] {
        assert!(AttentionTileGraph::new(v, layer, tokens).is_err());
    }
    for (model, layers, vars) in [(Vocabulary::Llama3_8B, 32, 25), (v, 48, 26)] {
        let graph = AttentionTileGraph::new(model, layers - 1, 1025).unwrap();
        let coords: Vec<_> = graph.tiles().collect();
        assert_eq!(coords.len(), 3);
        assert!(coords.iter().all(|c| c.sd_tile_vars == vars
            && c.obd_tile_vars == 22
            && u32::from(c.sd_tile_vars) <= MAX_ATTENTION_VARS));
        assert_eq!(
            graph.tile_ranges(&coords[2]).unwrap(),
            (1024..1025, 1024..1025)
        );
        assert!(graph.tile(0, 1).is_err());
        assert!(graph.tile(usize::MAX, 0).is_err());
        for malformed in [
            AttentionTileCoord {
                is_diagonal: false,
                ..coords[2]
            },
            AttentionTileCoord {
                sd_tile_vars: 1,
                ..coords[2]
            },
            AttentionTileCoord {
                layer_idx: 0,
                ..coords[2]
            },
        ] {
            assert!(graph.tile_ranges(&malformed).is_err());
        }
    }
    let local = AttentionTileGraph::new(v, 0, 8193).unwrap();
    assert_eq!(local.tiles().count(), 37);
    assert!(local.tile(8, 7).is_err());
    assert_eq!(
        local.tile_ranges(&local.tile(8, 8).unwrap()).unwrap(),
        (8192..8193, 8192..8193)
    );
    let global = AttentionTileGraph::new(v, 3, 1 << 20).unwrap();
    assert!(global.tile(8, 7).is_ok());
    assert_eq!(global.tiles().count(), 1024 * 1025 / 2);

    for h in 0..40 {
        validate_gqa_group(v, h, h / 5).unwrap();
    }
    assert!(validate_gqa_group(v, 5, 0).is_err());
    assert!(validate_gqa_group(v, 40, 8).is_err());
    let queries = [F::ONE; 40];
    let groups = [F::ONE; 8];
    let head_40 = [F::ZERO, F::ZERO, F::ZERO, F::ONE, F::ZERO, F::ONE];
    assert_eq!(
        gqa_broadcast_product(v, &head_40, &queries, &groups).unwrap(),
        F::ZERO
    );
    assert!(gqa_broadcast_product(v, &head_40[..5], &queries, &groups).is_err());
    assert!(gqa_broadcast_product(v, &head_40, &queries[..32], &groups).is_err());
}
