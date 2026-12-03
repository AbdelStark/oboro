use super::heads_per_group;
use crate::{MoeError, Vocabulary, CAUSAL_TILE_DIM, IROPE_CHUNK_SIZE};
use core::ops::Range;
use oboro_core::ExtensionField;

pub const MAX_ATTENTION_VARS: u32 = 30;
const BLOCK_BITS: usize = CAUSAL_TILE_DIM.ilog2() as usize;

/// One physical score tile in the prefill graph. Query and key block indices
/// are absolute in the current sequence. The score domain includes padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionTileCoord {
    pub layer_idx: usize,
    pub q_block: usize,
    pub k_block: usize,
    pub is_diagonal: bool,
    pub sd_tile_vars: u8,
    pub obd_tile_vars: u8,
}

/// Lower-triangular prefill schedule. Maverick local layers also omit all
/// cross-chunk blocks. Physical row/key ranges exclude final-block padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionTileGraph {
    model: Vocabulary,
    layer_idx: usize,
    tokens: usize,
}

impl AttentionTileGraph {
    pub fn new(model: Vocabulary, layer_idx: usize, tokens: usize) -> Result<Self, MoeError> {
        let layers = match model {
            Vocabulary::Llama3_8B => 32,
            Vocabulary::Maverick => 48,
        };
        if layer_idx >= layers || !(1..=1 << 20).contains(&tokens) {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        Ok(Self {
            model,
            layer_idx,
            tokens,
        })
    }

    pub fn model(&self) -> Vocabulary {
        self.model
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Number of real query heads; every physical KV head serves one group.
    pub fn query_heads(&self) -> usize {
        8 * heads_per_group(self.model)
    }

    pub(super) fn first_key_block(&self, query: usize) -> usize {
        if self.model == Vocabulary::Maverick && crate::irope::maverick_uses_irope(self.layer_idx) {
            let blocks_per_chunk = IROPE_CHUNK_SIZE / CAUSAL_TILE_DIM;
            query / blocks_per_chunk * blocks_per_chunk
        } else {
            0
        }
    }

    fn coordinate(&self, q_block: usize, k_block: usize) -> AttentionTileCoord {
        let head_bits = self.query_heads().next_power_of_two().ilog2() as usize;
        AttentionTileCoord {
            layer_idx: self.layer_idx,
            q_block,
            k_block,
            is_diagonal: q_block == k_block,
            sd_tile_vars: (2 * BLOCK_BITS + head_bits) as u8,
            obd_tile_vars: (2 * BLOCK_BITS + 2) as u8,
        }
    }

    /// Looks up a tile, rejecting future, out-of-range and omitted local-layer blocks.
    pub fn tile(&self, q_block: usize, k_block: usize) -> Result<AttentionTileCoord, MoeError> {
        if q_block >= self.tokens.div_ceil(CAUSAL_TILE_DIM)
            || !(self.first_key_block(q_block)..=q_block).contains(&k_block)
        {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        Ok(self.coordinate(q_block, k_block))
    }

    /// Counts the same tile coordinates as `tiles()` without walking them.
    pub fn tile_count(&self) -> u64 {
        let blocks = self.tokens.div_ceil(CAUSAL_TILE_DIM) as u64;
        let triangular = |n: u64| n * (n + 1) / 2;
        if self.model == Vocabulary::Maverick && crate::irope::maverick_uses_irope(self.layer_idx) {
            let per_chunk = (IROPE_CHUNK_SIZE / CAUSAL_TILE_DIM) as u64;
            blocks / per_chunk * triangular(per_chunk) + triangular(blocks % per_chunk)
        } else {
            triangular(blocks)
        }
    }

    /// Streams tile coordinates in query-block then key-block order without
    /// allocating the quadratic schedule.
    pub fn tiles(&self) -> impl Iterator<Item = AttentionTileCoord> + '_ {
        self.tiles_for_query_blocks(0..self.tokens.div_ceil(CAUSAL_TILE_DIM))
    }

    pub(super) fn tiles_for_query_blocks(
        &self,
        queries: Range<usize>,
    ) -> impl Iterator<Item = AttentionTileCoord> + '_ {
        queries.flat_map(move |q| (self.first_key_block(q)..=q).map(move |k| self.coordinate(q, k)))
    }

    pub(super) fn block_range(&self, block: usize) -> Range<usize> {
        let start = block * CAUSAL_TILE_DIM;
        start..(start + CAUSAL_TILE_DIM).min(self.tokens)
    }

    /// Validates all public coordinate fields and returns real query and key spans.
    pub fn tile_ranges(
        &self,
        coord: &AttentionTileCoord,
    ) -> Result<(Range<usize>, Range<usize>), MoeError> {
        if *coord != self.tile(coord.q_block, coord.k_block)? {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        Ok((
            self.block_range(coord.q_block),
            self.block_range(coord.k_block),
        ))
    }

    /// Visits every real query row in each tile with its permitted key interval.
    /// Strict lower tiles use the whole key span; diagonals apply the shared
    /// inclusive lower triangle in local coordinates.
    pub fn causal_rows(
        &self,
    ) -> impl Iterator<Item = (AttentionTileCoord, usize, Range<usize>)> + '_ {
        self.tiles().flat_map(move |coord| {
            let queries = self.block_range(coord.q_block);
            let keys = self.block_range(coord.k_block);
            queries.map(move |query| {
                let end = if coord.is_diagonal {
                    query + 1
                } else {
                    keys.end
                };
                (coord, query, keys.start..end)
            })
        })
    }

    /// Evaluates only the causal factor on the full padded local cube. Strict
    /// lower tiles contribute the constant one. The physical query/key extents
    /// are separate geometry, available through [`Self::tile_ranges`].
    pub fn causal_factor<F: ExtensionField>(
        &self,
        coord: &AttentionTileCoord,
        query: &[F; BLOCK_BITS],
        key: &[F; BLOCK_BITS],
    ) -> Result<F, MoeError> {
        self.tile_ranges(coord)?;
        Ok(if coord.is_diagonal {
            diagonal_causal_mle(query, key)
        } else {
            F::ONE
        })
    }
}

/// Evaluates the single static inclusive relation `key <= query` on a 1024²
/// tile. Coordinates are least significant first. From the high end, a first
/// unequal bit contributes exactly when the query bit is one and key bit zero.
pub fn diagonal_causal_mle<F: ExtensionField>(query: &[F; BLOCK_BITS], key: &[F; BLOCK_BITS]) -> F {
    let mut equal = F::ONE;
    let mut less = F::ZERO;
    for (&q, &k) in query.iter().zip(key).rev() {
        let q_one_k_zero = q * (F::ONE - k);
        let q_zero_k_one = (F::ONE - q) * k;
        less += equal * q_one_k_zero;
        equal *= F::ONE - q_one_k_zero - q_zero_k_one;
    }
    less + equal
}
