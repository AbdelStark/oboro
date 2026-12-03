//! Maverick `iRoPE` (`8,192`-chunked $O(T \cdot 8192)$ linear-in-$T$ local attention) + `NoPE`
//! global temperature-tuned tile planner, plus `NC-iRoPE-4` and `NC-0124` KV block guards.

use crate::router::MoeError;

pub const IROPE_CHUNK_SIZE: usize = 8_192;
pub const CAUSAL_TILE_DIM: usize = 1_024;
pub const KV_BLOCK_ALIGNMENT: usize = 1_024;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaverickTilePlan {
    pub seq_len: usize,
    pub tiles_per_irope_layer: u64,
    pub tiles_per_nope_layer: u64,
    pub naive_square_tiles_per_layer: u64,
    pub irope_layer_reduction_ratio: f64,
    pub whole_model_48l_reduction_ratio: f64,
}

/// Plans `1,024 x 1,024` causal tiles across Maverick's `36` `iRoPE` (`l mod 4 != 3`) and
/// `12` `NoPE` (`l mod 4 == 3`) layers at context length `seq_len` (multiple of `8,192`),
/// measuring exact score-cell cuts against unsplit square `T x T` domains.
pub fn plan_maverick_attention_tiles(seq_len: usize) -> MaverickTilePlan {
    assert!(seq_len >= IROPE_CHUNK_SIZE && seq_len % IROPE_CHUNK_SIZE == 0);
    let m_tiles = (seq_len / CAUSAL_TILE_DIM) as u64;
    let naive_square_tiles_per_layer = m_tiles * m_tiles;
    let lower_tri_tiles_per_layer = m_tiles * (m_tiles + 1) / 2;

    let num_chunks = (seq_len / IROPE_CHUNK_SIZE) as u64;
    // Each 8,192-token chunk has 8 tiles of 1,024 -> 8 * 9 / 2 = 36 causal tiles!
    let tiles_per_irope_layer = num_chunks * 36;
    let tiles_per_nope_layer = lower_tri_tiles_per_layer;

    let irope_layer_reduction_ratio =
        (naive_square_tiles_per_layer as f64) / (tiles_per_irope_layer as f64);

    let total_naive_48l = 48 * naive_square_tiles_per_layer;
    let total_hybrid_48l = 36 * tiles_per_irope_layer + 12 * tiles_per_nope_layer;
    let whole_model_48l_reduction_ratio = (total_naive_48l as f64) / (total_hybrid_48l as f64);

    MaverickTilePlan {
        seq_len,
        tiles_per_irope_layer,
        tiles_per_nope_layer,
        naive_square_tiles_per_layer,
        irope_layer_reduction_ratio,
        whole_model_48l_reduction_ratio,
    }
}

/// `NC-iRoPE-4`: Rejects any cross-chunk attention pair `(query_i, key_j)` on an `iRoPE` layer (`l mod 4 != 3`).
pub fn validate_irope_pair(layer: usize, query_i: usize, key_j: usize) -> Result<(), MoeError> {
    if key_j > query_i {
        return Err(MoeError::CrossChunkIRoPeViolation {
            layer,
            query_i,
            key_j,
        });
    }
    if layer % 4 != 3 && (query_i / IROPE_CHUNK_SIZE) != (key_j / IROPE_CHUNK_SIZE) {
        return Err(MoeError::CrossChunkIRoPeViolation {
            layer,
            query_i,
            key_j,
        });
    }
    Ok(())
}

/// Zero-lookup public chunk-constant temperature scaling on `NoPE` layers (`l mod 4 == 3`):
/// `tau(t) = 1 + 0.1 * ln(1 + floor((t + 1) / 8192))` (`17` public constants up to `128K`).
pub fn compute_nope_chunk_temperature(token_pos: usize) -> f64 {
    let chunk_c = (token_pos + 1) / IROPE_CHUNK_SIZE;
    1.0 + 0.1 * ((1 + chunk_c) as f64).ln()
}

/// `NC-0124`: Validates that every full KV summary block starts on an absolute `1,024`-key boundary,
/// even when incremental decode has `t_ctx % 1024 != 0`.
pub fn validate_kv_block_alignment(block_start_keys: &[usize]) -> Result<(), MoeError> {
    for &start in block_start_keys {
        if start % KV_BLOCK_ALIGNMENT != 0 {
            return Err(MoeError::MisalignedKvBlockBoundary {
                block_start_key: start,
                alignment: KV_BLOCK_ALIGNMENT,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn irope_linear_scaling_ratios_and_nc_guards() {
        let p_128k = plan_maverick_attention_tiles(131_072);
        // At 128K (128 tiles): 128*129/2 = 8,256 vs 16*36 = 576 -> 14.333x causal-tile cut (28.44x vs square 16,384).
        let vs_square_128k = ((128 * 128) as f64) / (p_128k.tiles_per_irope_layer as f64);
        assert!((vs_square_128k - 28.444_444).abs() < 1e-4);

        let p_1m = plan_maverick_attention_tiles(1_048_576);
        let vs_square_1m = ((1024 * 1024) as f64) / (p_1m.tiles_per_irope_layer as f64);
        assert!((vs_square_1m - 227.555_555).abs() < 1e-4);

        // NC-iRoPE-4: (8192, 8191) rejected on iRoPE layer 0, allowed on NoPE layer 3!
        assert!(matches!(
            validate_irope_pair(0, 8_192, 8_191),
            Err(MoeError::CrossChunkIRoPeViolation { .. })
        ));
        assert!(validate_irope_pair(3, 8_192, 8_191).is_ok());

        // NC-0124: unaligned block start rejected!
        assert!(validate_kv_block_alignment(&[0, 1024, 2048]).is_ok());
        assert_eq!(
            validate_kv_block_alignment(&[0, 1025, 2049]),
            Err(MoeError::MisalignedKvBlockBoundary {
                block_start_key: 1025,
                alignment: 1024
            })
        );
    }
}
