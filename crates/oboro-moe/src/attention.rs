//! Public CPU attention geometry and exact head-axis contractions.

pub mod cluster_dfs;
pub mod dlsm;
pub mod prefix_trie;
pub mod pv;
pub mod rectangular;
pub mod rope;
pub mod rope_table;
mod tiles;

pub use cluster_dfs::{ClusterVisit, PublicPrefixBatch};
pub use dlsm::{validate_dlsm_kv_merge, DlsmKvBlockDescriptor, PublicKvCheckpoint};
pub use prefix_trie::{eval_prefix_trie_causal_mask_mle, PrefixTrieClusterHeader};
pub use pv::{fold_pv_value_limbs_rlc, PublicPvTile, PV_LIMB_COUNT_4BIT};
pub use rectangular::{rectangular_score_vars, RectangularAttentionPlan, RectangularAttentionTile};
pub use rope::{
    validate_rope_q14_table, RopeLanePlan, RopePairLayout, ROPE_Q14_MAX_PRODUCT_SPAN,
    ROPE_Q14_ROUND_BIAS, ROPE_Q14_SHARP_L1_MAX,
};
pub use rope_table::{BoundRopeQ14Table, RopeQ14Table};
pub use tiles::{diagonal_causal_mle, AttentionTileCoord, AttentionTileGraph, MAX_ATTENTION_VARS};

use crate::{MoeError, Vocabulary};
use oboro_core::ExtensionField;

fn heads_per_group(model: Vocabulary) -> usize {
    match model {
        Vocabulary::Llama3_8B => 4,
        Vocabulary::Maverick => 5,
    }
}

/// Physical KV group of a real query head in its model's registered order.
pub fn kv_group_for_head(model: Vocabulary, query_head: usize) -> Result<usize, MoeError> {
    let group = query_head / heads_per_group(model);
    if group >= 8 {
        return Err(MoeError::InvalidAttentionGeometry);
    }
    Ok(group)
}

/// Checks a public source's declared KV routing for this physical query head.
pub fn validate_gqa_group(
    model: Vocabulary,
    query_head: usize,
    claimed_group: usize,
) -> Result<(), MoeError> {
    if kv_group_for_head(model, query_head)? != claimed_group {
        return Err(MoeError::InvalidAttentionGeometry);
    }
    Ok(())
}

/// Multilinear extension of `query[h] * kv[floor(h/ratio)]` in the head axis.
///
/// `head_point[b]` evaluates bit `b` (least significant first). Query heads
/// 40..64 of the padded Maverick cube have zero value. Every KV group is held
/// at its Boolean index while interpolating the query-head products.
pub fn gqa_broadcast_product<F: ExtensionField>(
    model: Vocabulary,
    head_point: &[F],
    query_by_head: &[F],
    kv_by_group: &[F; 8],
) -> Result<F, MoeError> {
    let ratio = heads_per_group(model);
    let num_heads = ratio * kv_by_group.len();
    let padded = num_heads.next_power_of_two();
    if query_by_head.len() != num_heads || head_point.len() != padded.ilog2() as usize {
        return Err(MoeError::InvalidAttentionGeometry);
    }
    let mut weights = [F::ZERO; 64];
    weights[0] = F::ONE;
    for (bit, &r) in head_point.iter().enumerate() {
        let half = 1 << bit;
        for i in 0..half {
            let high = r * weights[i];
            weights[i] -= high;
            weights[i + half] = high;
        }
    }

    let mut value = F::ZERO;
    for (group, queries) in query_by_head.chunks_exact(ratio).enumerate() {
        let first = group * ratio;
        let mut group_sum = F::ZERO;
        for (&q, &mass) in queries.iter().zip(&weights[first..first + ratio]) {
            group_sum += mass * q;
        }
        value += group_sum * kv_by_group[group];
    }
    Ok(value)
}

#[cfg(test)]
mod tests;
