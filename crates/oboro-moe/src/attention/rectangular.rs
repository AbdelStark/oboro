//! Public host schedule for new queries over an aligned KV prefix and the new suffix.
//! Key and query ranges use absolute token indices throughout.

use super::{heads_per_group, AttentionTileCoord, AttentionTileGraph};
use crate::irope::MAX_CONTEXT;
use crate::{validate_kv_block_alignment, MoeError, Vocabulary, CAUSAL_TILE_DIM};
use core::ops::Range;

fn axis_bits(n: usize) -> u32 {
    n.next_power_of_two().ilog2()
}

fn score_vars(heads: usize, queries: usize, keys: usize) -> u32 {
    axis_bits(heads) + axis_bits(queries) + axis_bits(keys)
}

/// Number of Boolean variables of the unsplit head × new-query × absolute-key
/// score cube. This describes the padded shape, independent of wire admission
/// and of local-window sparsity. Large turns can require more than 30 variables
/// in this whole cube; the emitted physical tiles are bounded independently.
pub fn rectangular_score_vars(
    model: Vocabulary,
    query_rows: usize,
    key_rows: usize,
) -> Result<u32, MoeError> {
    if !(1..=MAX_CONTEXT).contains(&key_rows) || !(1..=key_rows).contains(&query_rows) {
        return Err(MoeError::InvalidAttentionGeometry);
    }
    Ok(score_vars(8 * heads_per_group(model), query_rows, key_rows))
}

/// One physical score tile of a new-query window. The absolute token blocks
/// are fixed at 1,024; the final real key and query spans can be shorter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RectangularAttentionTile {
    coord: AttentionTileCoord,
    queries: Range<usize>,
    keys: Range<usize>,
}

impl RectangularAttentionTile {
    /// Absolute query/key block indices and the physical tile's domain sizes.
    pub fn coord(&self) -> AttentionTileCoord {
        self.coord
    }

    pub fn query_rows(&self) -> Range<usize> {
        self.queries.clone()
    }
    pub fn key_rows(&self) -> Range<usize> {
        self.keys.clone()
    }

    /// The padded head, query and key bit counts for just this tile.
    pub fn score_vars(&self) -> u32 {
        u32::from(self.coord.sd_tile_vars)
    }

    /// Every real new query in this tile and the real causal keys it reads.
    pub fn causal_rows(self) -> impl Iterator<Item = (usize, Range<usize>)> {
        let start = self.keys.start;
        let end = self.keys.end;
        self.queries.map(move |q| (q, start..end.min(q + 1)))
    }
}

/// Checked rectangular decode plan. The cache length is a multiple of 1,024;
/// the new suffix may have any positive length within the total context cap.
/// This type schedules indices. Authenticating the KV contents is a separate step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RectangularAttentionPlan {
    graph: AttentionTileGraph,
    t_ctx: usize,
}

impl RectangularAttentionPlan {
    /// Plan only queries `t_ctx..t_ctx+t_new`, including each query's current key.
    pub fn new(
        model: Vocabulary,
        layer_idx: usize,
        t_ctx: usize,
        t_new: usize,
    ) -> Result<Self, MoeError> {
        if t_new == 0 {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        let total = t_ctx
            .checked_add(t_new)
            .ok_or(MoeError::InvalidAttentionGeometry)?;
        let graph = AttentionTileGraph::new(model, layer_idx, total)?;
        validate_kv_block_alignment(&[t_ctx])?;
        Ok(Self { graph, t_ctx })
    }

    /// Physical absolute range of the new queries.
    pub fn query_rows(&self) -> Range<usize> {
        self.t_ctx..self.graph.tokens()
    }

    /// Number of real keys after the new suffix has been appended.
    pub fn total_keys(&self) -> usize {
        self.graph.tokens()
    }

    /// Size in variables of the entire rectangle before block partitioning.
    pub fn score_vars(&self) -> u32 {
        score_vars(
            self.graph.query_heads(),
            self.query_rows().len(),
            self.total_keys(),
        )
    }

    /// All active keys for a new query. Local Maverick layers begin at the
    /// absolute start of the query's 8,192-token chunk.
    pub fn key_range_at(&self, query: usize) -> Result<Range<usize>, MoeError> {
        if !self.query_rows().contains(&query) {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        let first = self.graph.first_key_block(query / CAUSAL_TILE_DIM);
        Ok(first * CAUSAL_TILE_DIM..query + 1)
    }

    fn rectangular_tile(&self, mut coord: AttentionTileCoord) -> RectangularAttentionTile {
        let queries = self.graph.block_range(coord.q_block);
        let keys = self.graph.block_range(coord.k_block);
        coord.sd_tile_vars = score_vars(self.graph.query_heads(), queries.len(), keys.len()) as u8;
        RectangularAttentionTile {
            coord,
            queries,
            keys,
        }
    }

    /// Get a causal tile for this query suffix using absolute block indices.
    pub fn tile(
        &self,
        q_block: usize,
        k_block: usize,
    ) -> Result<RectangularAttentionTile, MoeError> {
        if q_block < self.t_ctx / CAUSAL_TILE_DIM {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        Ok(self.rectangular_tile(self.graph.tile(q_block, k_block)?))
    }

    /// Stream just the new query blocks, ordered by absolute query then key block.
    pub fn tiles(&self) -> impl Iterator<Item = RectangularAttentionTile> + '_ {
        let blocks = self.t_ctx / CAUSAL_TILE_DIM..self.graph.tokens().div_ceil(CAUSAL_TILE_DIM);
        self.graph
            .tiles_for_query_blocks(blocks)
            .map(|coord| self.rectangular_tile(coord))
    }

    /// Visits the actual query/key pairs in block order; a query can have multiple key spans.
    pub fn causal_rows(&self) -> impl Iterator<Item = (usize, Range<usize>)> + '_ {
        self.tiles().flat_map(RectangularAttentionTile::causal_rows)
    }
}

#[cfg(test)]
mod tests;
