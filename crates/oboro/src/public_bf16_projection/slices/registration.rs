//! Offline enrollment. The registrar already trusts the registry's salted
//! sources. It recomputes the public bounds from those same physical tensors.
use super::*;
use crate::public_bf16_model::{projection_name, projection_shape};
use oboro_prover::{certify::Llama31Bf16Checkpoint, ProverError};

/// Derive an OBNX catalog independently of the issuer. The caller must
/// authenticate the registry before enrollment and distribute the SHA-512
/// digest of the result to the receiver through a trusted channel.
/// This checks the raw tensors and grids, not the original PCS encoding.
pub fn enroll_catalog(
    registry: &ModelRegistry,
    checkpoint: &mut Llama31Bf16Checkpoint,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    // Registry admission fixes every tile extent and caps each digit count.
    let mut sources = 0;
    let mut planes = 0;
    for slot in 0..PROJECTION_COUNT {
        for tile in registry.tiles(projection_role(slot)?)? {
            sources += 1;
            if sources > limits.max_sources as usize
                || tile.rows > MAX_ROWS
                || tile.weight_grid.len() > MAX_PLANES
            {
                return Err(invalid("unsupported public slice catalog"));
            }
            planes += tile.weight_grid.len();
        }
    }
    let mut frame = wire::begin_frame(
        CATALOG,
        VERSION,
        64 + 9 * planes,
        cap(limits).min(limits.max_obm_bytes),
    )?;
    frame.extend(registry.digest());
    for slot in 0..PROJECTION_COUNT {
        let role = projection_role(slot)?;
        let (rows, k) = projection_shape(role)?;
        let (words, digest) = checkpoint
            .read_bf16_words(&projection_name(role), rows * k)
            .map_err(ProverError::Shard)?;
        append_projection(&mut frame, registry.tiles(role)?, &words, digest)?;
    }
    RegisteredTile::from_registry(registry, &sha512(&frame), &frame, limits)?;
    Ok(frame)
}

fn append_projection(
    frame: &mut Vec<u8>,
    tiles: &[Bf16ProjectionAnchor],
    mut words: &[u16],
    digest: [u8; 64],
) -> Result<(), OboroError> {
    // A tile may omit the tensor's lowest occupied bit.
    let grid = Bf16DigitGrid::from_words(words)?;
    for tile in tiles {
        if tile.raw_sha512 != digest || tile.weight_grid != grid {
            return Err(invalid("checkpoint differs from registered slice source"));
        }
        let (live, rest) = words
            .split_at_checked(tile.rows * tile.k)
            .ok_or_else(|| invalid("truncated slice tensor"))?;
        words = rest;
        for n in PlaneNorm::from_tile(grid, live, tile.k)? {
            frame.push(n.max);
            frame.extend(n.one.to_le_bytes());
            frame.extend(n.squared.to_le_bytes());
        }
    }
    if !words.is_empty() {
        return Err(invalid("unregistered slice tensor rows"));
    }
    Ok(())
}

#[test]
fn the_last_tile_uses_the_whole_tensor_digest_and_grid() {
    use crate::public_bf16_model::tile_templates;
    let w = [0x3c00u16, 0x3f80];
    let hash = sha512(&[0, 0x3c, 0x80, 0x3f]);
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    let mut tile = tile_templates(projection_role(0).unwrap(), grid, hash)
        .unwrap()
        .remove(0);
    tile.rows = 1;
    tile.k = 1;
    let mut tiles = [tile.clone(), tile];
    let mut out = Vec::new();
    append_projection(&mut out, &tiles, &w, hash).unwrap();
    let one = [1u8, 1, 0, 0, 0, 1, 0, 0, 0];
    assert_eq!(out, [one, [0; 9], [0; 9], one].concat());
    assert!(append_projection(&mut vec![], &tiles[..1], &w, hash).is_err());
    tiles[1].raw_sha512[63] ^= 1;
    assert!(append_projection(&mut vec![], &tiles, &w, hash).is_err());
    tiles[1].raw_sha512 = hash;
    tiles[1].weight_grid = Bf16DigitGrid::from_words(&w[1..]).unwrap();
    assert!(append_projection(&mut vec![], &tiles, &w, hash).is_err());
}
