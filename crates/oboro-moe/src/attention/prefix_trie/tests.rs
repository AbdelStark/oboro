use super::*;
use oboro_core::{Ext12M31, Ext16M31};

fn branch(prefix: usize, suffix: usize) -> PrefixTrieClusterHeader {
    PrefixTrieClusterHeader {
        trie_edge_id: [1; 32],
        t_sys: prefix,
        t_suf: suffix,
        fixed_fanout: 8,
        kv_sys_root: [2; 64],
        kv_prev_root: [3; 64],
        kv_next_root: [4; 64],
    }
}

fn bits<F: ExtensionField>(index: usize, width: usize) -> Vec<F> {
    (0..width)
        .map(|b| F::from_i64(((index >> b) & 1) as i64))
        .collect()
}

fn basis<F: ExtensionField>(point: &[F], index: usize) -> F {
    point
        .iter()
        .enumerate()
        .fold(F::ONE, |product, (b, &coordinate)| {
            product
                * if index & (1 << b) == 0 {
                    F::ONE - coordinate
                } else {
                    coordinate
                }
        })
}

// For each real suffix query, construct its key list by adjoining a complete
// system prefix to the visible suffix prefix. Other branch keys are absent.
fn truth_table(header: &PrefixTrieClusterHeader, q_bits: usize, k_bits: usize) -> Vec<Vec<bool>> {
    let mut mask = vec![vec![false; 1 << k_bits]; 1 << q_bits];
    for (q, row) in mask.iter_mut().enumerate().take(header.t_suf) {
        row[..header.t_sys].fill(true);
        for suffix_key in 0..=q {
            row[header.t_sys + suffix_key] = true;
        }
    }
    mask
}

#[test]
fn all_boolean_pairs_include_the_whole_prefix_and_only_the_causal_suffix() {
    type F = Ext12M31;
    for (prefix, suffix, q_bits, k_bits) in [
        (0, 1, 0, 0),
        (1, 0, 0, 1),
        (0, 3, 2, 2),
        (1, 4, 3, 3),
        (3, 3, 2, 3),
        (7, 2, 1, 4),
        (1, 2, 3, 2),
    ] {
        let header = branch(prefix, suffix);
        for (q, row) in truth_table(&header, q_bits, k_bits).iter().enumerate() {
            for (k, &visible) in row.iter().enumerate() {
                let expected = if visible { F::ONE } else { F::ZERO };
                assert_eq!(
                    eval_prefix_trie_causal_mask_mle(&header, &bits(q, q_bits), &bits(k, k_bits)),
                    Ok(expected),
                    "prefix={prefix} suffix={suffix} q={q} k={k}"
                );
            }
        }
    }
}

fn check_interpolation<F: ExtensionField>(coordinate: F) {
    for (prefix, suffix, q_bits, k_bits) in [
        (0, 1, 2, 3),
        (3, 0, 1, 2),
        (3, 3, 2, 3),
        (6, 3, 3, 4),
        (1, 4, 4, 3),
    ] {
        let header = branch(prefix, suffix);
        let rq: Vec<_> = (0..q_bits)
            .map(|b| coordinate + F::from_i64(2 + b as i64))
            .collect();
        let rk: Vec<_> = (0..k_bits)
            .map(|b| F::from_i64(13 - b as i64) - coordinate)
            .collect();
        let mut expected = F::ZERO;
        for (q, row) in truth_table(&header, q_bits, k_bits).iter().enumerate() {
            for (k, &visible) in row.iter().enumerate() {
                if visible {
                    expected += basis(&rq, q) * basis(&rk, k);
                }
            }
        }
        assert_eq!(
            eval_prefix_trie_causal_mask_mle(&header, &rq, &rk),
            Ok(expected)
        );
    }
}

#[test]
fn both_challenge_fields_match_direct_multilinear_interpolation() {
    check_interpolation(Ext12M31::W);
    check_interpolation(Ext16M31::Z);
}

#[test]
fn equal_padded_shape_can_have_distinct_public_mask_values() {
    // Both branches occupy three real positions with the same fanout. The
    // same physical query row 1 is real for a two-token suffix and padding
    // for a one-token suffix. Publishing this scalar distinguishes the splits.
    let rq = bits::<Ext12M31>(1, 1);
    let rk = bits::<Ext12M31>(2, 2);
    assert_eq!(
        eval_prefix_trie_causal_mask_mle(&branch(1, 2), &rq, &rk),
        Ok(Ext12M31::ONE)
    );
    assert_eq!(
        eval_prefix_trie_causal_mask_mle(&branch(2, 1), &rq, &rk),
        Ok(Ext12M31::ZERO)
    );
}

#[test]
fn largest_padded_shape_allows_every_key_for_the_sole_real_query() {
    type F = Ext12M31;
    let header = branch((1 << 20) - 1, 1);
    let rq = [F::W; 20];
    let rk = [F::W + F::ONE; 20];
    assert_eq!(
        eval_prefix_trie_causal_mask_mle(&header, &rq, &rk),
        Ok(basis(&rq, 0))
    );
    assert_eq!(
        eval_prefix_trie_causal_mask_mle(&header, &[], &rk),
        Ok(F::ONE)
    );
}

#[test]
fn invalid_headers_and_widths_return_an_error_even_for_empty_suffixes() {
    type F = Ext12M31;
    let zero = [F::ZERO; 21];
    let mut no_children = branch(2, 0);
    no_children.fixed_fanout = 0;
    for (header, q_bits, k_bits) in [
        (no_children, 0, 1),
        (branch(0, 0), 0, 0),
        (branch(usize::MAX, 1), 1, 1),
        (branch(1 << 20, 1), 20, 20),
        (branch(4, 0), 0, 1),
        (branch(0, 3), 1, 2),
        (branch(3, 3), 2, 2),
        (branch(1, 0), 21, 0),
        (branch(1, 0), 0, 21),
    ] {
        assert_eq!(
            eval_prefix_trie_causal_mask_mle(&header, &zero[..q_bits], &zero[..k_bits]),
            Err(MoeError::InvalidKvGeometry)
        );
    }
}
